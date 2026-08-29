import numpy as np
import pandas as pd
import random
import string
from difflib import SequenceMatcher
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier

# Import synthetic data generator from your existing script
# from your_script import generate_synthetic_batch


def extract_pair_features(l_row, b_row):
    """
    Extracts numerical feature vectors for any ledger-bank pair.
    """
    # 1. Reference similarity score
    ref_sim = SequenceMatcher(None, str(l_row['reference']), str(b_row['reference'])).ratio()

    # 2. Relative amount difference
    amt_diff = abs(l_row['amount'] - b_row['amount'])
    amt_ratio = amt_diff / max(l_row['amount'], 1.0)

    # 3. Absolute day difference
    date_diff = abs((l_row['date'] - b_row['date']).days)

    # 4. Exact entity match binary
    entity_match = 1.0 if l_row['entity'] == b_row['entity'] else 0.0

    return [ref_sim, amt_ratio, date_diff, entity_match]


class MLReconciliationAgent:
    """
    ML-driven FinOps reconciliation model:
    1. Trains a Random Forest Classifier on pairwise similarity features vs ground truth labels.
    2. Uses model-predicted probability estimates to populate a similarity matrix.
    3. Executes the Hungarian Algorithm (linear_sum_assignment) for optimal global matching.
    """

    def __init__(self, n_estimators=100, random_state=42):
        self.model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
        self.is_trained = False

    def train(self, df_ledger, df_bank):
        """
        Generates pairwise training instances and fits the classifier.
        """
        X_train = []
        y_train = []

        for _, l_row in df_ledger.iterrows():
            for _, b_row in df_bank.iterrows():
                features = extract_pair_features(l_row, b_row)
                
                # Label is 1 if both share a valid truth_id, else 0
                is_match = (
                    l_row['_truth_id'] is not None
                    and l_row['_truth_id'] == b_row['_truth_id']
                )

                X_train.append(features)
                y_train.append(1 if is_match else 0)

        self.model.fit(X_train, y_train)
        self.is_trained = True

    def _predict_score_matrix(self, df_ledger, df_bank):
        """
        Predicts match probabilities across all ledger x bank pairs.
        """
        n, m = len(df_ledger), len(df_bank)
        pair_features = []

        for _, l_row in df_ledger.iterrows():
            for _, b_row in df_bank.iterrows():
                pair_features.append(extract_pair_features(l_row, b_row))

        # Predict probability of match class (1)
        probabilities = self.model.predict_proba(pair_features)[:, 1]
        return probabilities.reshape(n, m)

    def run_reconciliation(self, df_ledger, df_bank, match_threshold=0.75):
        if not self.is_trained:
            raise ValueError("Model must be trained via `.train()` prior to running reconciliation.")

        score_matrix = self._predict_score_matrix(df_ledger, df_bank)

        # Maximize global probability matching via Hungarian algorithm
        row_idx, col_idx = linear_sum_assignment(-score_matrix)

        matched_pairs = []
        matched_ledger_idx = set()
        matched_bank_idx = set()
        correct_count = 0

        for i, j in zip(row_idx, col_idx):
            score = score_matrix[i, j]
            if score < match_threshold:
                continue

            l_row = df_ledger.iloc[i]
            b_row = df_bank.iloc[j]
            amt_diff = round(abs(l_row['amount'] - b_row['amount']), 2)

            is_correct = (
                l_row['_truth_id'] is not None
                and l_row['_truth_id'] == b_row['_truth_id']
            )
            if is_correct:
                correct_count += 1

            matched_pairs.append({
                "Internal ID": l_row['internal_id'],
                "Bank ID": b_row['bank_id'],
                "Entity": l_row['entity'],
                "Ledger Amt": f"${l_row['amount']:,.2f}",
                "Bank Amt": f"${b_row['amount']:,.2f}",
                "Variance": f"${amt_diff:,.2f}",
                "Date Diff (Days)": abs((l_row['date'] - b_row['date']).days),
                "ML Confidence": f"{score * 100:.1f}%",
                "Status": "MATCHED" if amt_diff == 0 else "MATCHED W/ VARIANCE",
                "Verified Correct": "✅" if is_correct else "⚠️ WRONG PAIRING",
            })

            matched_ledger_idx.add(i)
            matched_bank_idx.add(j)

        unmatched_ledger_idx = set(range(len(df_ledger))) - matched_ledger_idx
        unmatched_bank_idx = set(range(len(df_bank))) - matched_bank_idx

        exc_ledger = df_ledger.iloc[sorted(unmatched_ledger_idx)].copy()
        exc_bank = df_bank.iloc[sorted(unmatched_bank_idx)].copy()

        total = len(df_ledger)
        match_rate = (len(matched_pairs) / total) * 100 if total > 0 else 0.0
        precision = (correct_count / len(matched_pairs)) * 100 if matched_pairs else 0.0

        return pd.DataFrame(matched_pairs), exc_ledger, exc_bank, match_rate, precision
