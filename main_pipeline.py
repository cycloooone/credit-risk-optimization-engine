import duckdb
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import gurobipy as gp
from gurobipy import GRB

print("--- 1. INITIALIZING DUCKDB WAREHOUSE ---")
con = duckdb.connect('credit_warehouse.duckdb')

# Load Kaggle CSV directly into DuckDB
con.execute("""
    CREATE TABLE IF NOT EXISTS raw_credit_data AS 
    SELECT * FROM read_csv_auto('UCI_Credit_Card.csv');
""")
print("Data loaded into SQL successfully.")

print("\n--- 2. SQL FEATURE ENGINEERING ---")
# Extract features using SQL CTEs
df = con.execute("""
    WITH customer_features AS (
        SELECT 
            ID AS customer_id,
            LIMIT_BAL AS current_credit_limit,
            AGE,
            PAY_0 AS latest_pay_status,
            (CASE WHEN PAY_0 > 0 THEN 1 ELSE 0 END +
             CASE WHEN PAY_2 > 0 THEN 1 ELSE 0 END +
             CASE WHEN PAY_3 > 0 THEN 1 ELSE 0 END) AS delinquent_months,
            ROUND((BILL_AMT1 + BILL_AMT2 + BILL_AMT3) / NULLIF(LIMIT_BAL * 3, 0), 4) AS utilization_ratio,
            "default.payment.next.month" AS target_default
        FROM raw_credit_data
    )
    SELECT * FROM customer_features 
    WHERE utilization_ratio IS NOT NULL;
""").df()
print(f"Engineered features for {len(df)} customers.")

print("\n--- 3. XGBOOST MACHINE LEARNING ---")
features = ['current_credit_limit', 'AGE', 'latest_pay_status', 'delinquent_months', 'utilization_ratio']
X = df[features]
y = df['target_default']

X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
    X, y, df['customer_id'], test_size=0.3, random_state=42, stratify=y
)

model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)

y_probs = model.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, y_probs)
print(f"XGBoost Model ROC-AUC Score: {roc_auc:.4f}")

# Save predictions back to the database
scoring_df = pd.DataFrame({
    'customer_id': ids_test,
    'requested_limit': X_test['current_credit_limit'],
    'predicted_p_default': y_probs
})
con.execute("CREATE OR REPLACE TABLE model_predictions AS SELECT * FROM scoring_df")

print("\n--- 4. GUROBI OPTIMIZATION ENGINE ---")
data = con.execute("SELECT * FROM model_predictions").df()

# To keep the solver fast and within Gurobi's free academic limits, we'll optimize a batch of 500 applicants
data = data.head(500) 

N = len(data)
customer_ids = data['customer_id'].values
L = data['requested_limit'].values
p = data['predicted_p_default'].values

# Business Constraints - Adjusted for a high-risk credit portfolio
interest_rate = 0.25          # 25% APR to compensate for higher risk
loss_given_default = 0.50     # Assume we recover 50% through collections
TOTAL_BUDGET = 5_000_000      
MAX_PORTFOLIO_RISK = 0.15     # Relaxed to 15% maximum portfolio risk

expected_profit = (interest_rate * L * (1 - p)) - (loss_given_default * L * p)

# Gurobi MILP Model
m = gp.Model("Enterprise_Credit_Optimization")
m.setParam('OutputFlag', 0)

x = m.addVars(N, vtype=GRB.BINARY, name="approve")
m.setObjective(gp.quicksum(expected_profit[i] * x[i] for i in range(N)), GRB.MAXIMIZE)
m.addConstr(gp.quicksum(L[i] * x[i] for i in range(N)) <= TOTAL_BUDGET, "Capital_Cap")
m.addConstr(gp.quicksum((p[i] - MAX_PORTFOLIO_RISK) * L[i] * x[i] for i in range(N)) <= 0, "Risk_Cap")

m.optimize()

# Extract Results
allocations = []
for i in range(N):
    if x[i].X > 0.5:
        allocations.append({
            'customer_id': customer_ids[i],
            'approved_limit': L[i],
            'predicted_risk': p[i],
            'expected_profit': expected_profit[i]
        })

# Initialize DataFrame with strict columns so it doesn't crash if empty
df_allocations = pd.DataFrame(allocations, columns=['customer_id', 'approved_limit', 'predicted_risk', 'expected_profit'])

print("\n================== PORTFOLIO SUMMARY ==================")
print(f"Total Applications Processed: {N}")
print(f"Loans Approved: {len(df_allocations)} ({(len(df_allocations)/N)*100:.1f}%)")

if len(df_allocations) > 0:
    print(f"Total Capital Deployed: ${df_allocations['approved_limit'].sum():,.2f}")
    print(f"Expected Net Profit: ${df_allocations['expected_profit'].sum():,.2f}")
    actual_risk = (df_allocations['predicted_risk'] * df_allocations['approved_limit']).sum() / df_allocations['approved_limit'].sum()
    print(f"Weighted Portfolio Default Risk: {actual_risk*100:.2f}% (Must be <= {MAX_PORTFOLIO_RISK*100}%)")
else:
    print("Action: All applications rejected to satisfy strict risk constraints.")