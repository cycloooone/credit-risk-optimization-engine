# Enterprise Credit Risk Optimization Engine 🚀

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![DuckDB](https://img.shields.io/badge/DuckDB-In--Memory_SQL-yellow.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Machine_Learning-green.svg)
![Gurobi](https://img.shields.io/badge/Gurobi-Mathematical_Optimization-red.svg)

## Overview
Most Data Science projects stop at predicting risk. This project goes a step further by bridging the gap between **Machine Learning** and **Business Operations**. 

This repository contains an end-to-end pipeline that ingests raw credit data, engineers features using SQL, predicts individual default probabilities, and uses Mixed-Integer Linear Programming (MILP) to mathematically determine exactly which loans to approve to maximize net profit while strictly adhering to capital and risk constraints.

## Architecture

The pipeline is designed to simulate a modern, production-grade enterprise environment:

1. **Analytics Engineering (DuckDB):** Raw data is loaded directly into an in-memory SQL database. Features are engineered using complex CTEs to simulate working with Terabyte-scale cloud warehouses (preventing the "Pandas RAM crash").
2. **Machine Learning (XGBoost):** A gradient boosting classifier is trained to output continuous default probabilities (not just binary classes) with a high ROC-AUC score.
3. **Prescriptive Analytics (Gurobi):** The ML probabilities are fed into a mathematical solver. The solver evaluates millions of combinations to find the absolute optimal portfolio allocation.

## The Mathematical Model

The Gurobi engine solves the following business problem:

* **Objective:** Maximize Expected Net Profit
  `Sum( (Interest * Limit * (1 - p)) - (Loss_Given_Default * Limit * p) * x_i )`
* **Subject to Constraint 1 (Capital Cap):** The total approved credit limits cannot exceed the $5,000,000 treasury budget.
* **Subject to Constraint 2 (Risk Cap):** The weighted average default probability of the approved portfolio must not exceed 15.0%.

*(Where `p` is the predicted default probability from XGBoost, and `x_i` is the binary decision to approve or reject applicant `i`).*

## Results & Business Impact

Upon running the pipeline on a sample of 500 applicants, the solver efficiently bypassed high-risk/low-reward applicants and identified a highly profitable segment of "whales", deploying the exact maximum budget while remaining well under the risk threshold.

**Terminal Output:**
```text
================== PORTFOLIO SUMMARY ==================
Total Applications Processed: 500
Loans Approved: 12 (2.4%)
Total Capital Deployed: $5,000,000.00
Expected Net Profit: $1,065,609.71
Weighted Portfolio Default Risk: 4.92% (Must be <= 15.0%)