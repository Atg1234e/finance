#FinOps Reconciliation with ML
import streamlit as st
import pandas as pd
import numpy as np
import random
import string
from difflib import SequenceMatcher
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier

try:
    from rapidfuzz import fuzz, process as rf_process
    _HAS_RAPIDFUZZ = True
except ImportError:
    _HAS_RAPIDFUZZ = False

st.set_page_config(page_title="FinOps Reconciliation ML Agent", layout="wide")


# SYNTHETIC DATA GENERATOR

def generate_synthetic_batch(batch_size=60, noise_ratio=0.25, seed=None):
    # A None seed means "randomize this run" -- pulled from OS entropy so that
    # clicking "Run" repeatedly produces a genuinely different batch each time,
    # instead of silently regenerating the exact same data (and therefore the
    # exact same accuracy) on every click.
    if seed is None:
        seed = random.SystemRandom().randint(0, 2_000_000_000)
    rng = np.random.default_rng(seed)
    random.seed(seed)

    dates = pd.date_range(start="2026-08-01", periods=10, freq="D")
    entities = ["Acme Corp", "Stripe Payout", "AWS Cloud", "Vendor Inc", "Global Logistics", "Payroll Co"]
    entity_codes = {"Acme Corp": "ACM", "Stripe Payout": "STR", "AWS Cloud": "AWS",
                     "Vendor Inc": "VEN", "Global Logistics": "GLB", "Payroll Co": "PAY"}

    def _make_ref(entity):
        # Real invoice/PO/payment references aren't random strings -- they're
        # sequential numbers within a narrow per-vendor range (INV-1042,
        # INV-1043, ...). Drawing from a narrow range means unrelated
        # transactions from the same entity frequently land on close-by numbers,
        # so `reference` similarity is no longer a near-perfect unique key the
        # way a fully random 8-char string would be (two random strings almost
        # never resemble each other by chance, so previously any halfway-similar
        # reference was guaranteed to be the true match -- an unrealistically
        # easy shortcut that let the model hit 100% precision every run).
        return f"{entity_codes[entity]}-{int(rng.integers(1000, 1120))}"

    # Recurring / round-number amounts (payroll runs, subscriptions, standard
    # invoice totals) that legitimately show up more than once in a batch. Real
    # reconciliation is hard *because* amount+date alone don't uniquely identify
    # a transaction -- without amounts that collide, amt_diff by itself perfectly
    # separates true matches from noise (two independent uniform-random floats
    # essentially never land within a few dollars of each other), so the model
    # gets a trivially easy, unrealistic task and "solves" it with 100% precision
    # every time. Reusing a handful of amounts breaks that trivial separability.
    recurring_pool = [round(v, 2) for v in [499.00, 999.99, 1500.00, 250.50, 4999.00, 75.25, 2200.00, 1800.00]]

    ledger_data = []
    bank_data = []
    evil_twin_rows = []  # deliberately-planted decoys, added to bank_data after the main loop
    num_matches = int(batch_size * (1 - noise_ratio))

    # A fixed fraction of matches get an "evil twin": a decoy bank row cloned from
    # the SAME ledger transaction (identical amount, date, entity) but attached to
    # nothing (_truth_id=None). To make it a genuine trap rather than a near-miss,
    # the decoy is given the ledger row's ORIGINAL, uncorrupted reference, while the
    # real bank counterpart for that specific match is always given a corrupted one.
    # That means the decoy is a strictly better feature-match than the genuine
    # counterpart -- exactly the "duplicate submission with a cleaner reference
    # than the real payment" scenario that trips up real reconciliation systems.
    # Earlier attempts at randomized decoys never actually outscored the true pair
    # (its exact-reference match gave it a comfortable margin every time), so
    # precision stayed at 100% almost every run; this guarantees real, high-
    # confidence wrong pairings instead of only occasional, marginal ones.
    EVIL_TWIN_RATE = 0.05

    for i in range(num_matches):
        truth_id = f"PAIR-{i}"
        tx_id = f"TX-{1000 + i}"
        amt = random.choice(recurring_pool) if random.random() < 0.35 else round(rng.uniform(50.0, 5000.0), 2)
        dt = rng.choice(dates)
        entity = random.choice(entities)
        ref = _make_ref(entity)

        ledger_data.append({
            "internal_id": tx_id,
            "date": dt,
            "amount": amt,
            "entity": entity,
            "reference": ref,
            "_truth_id": truth_id,
        })

        variance_type = random.choice(["exact", "fee", "delay", "exact"])
        bank_amt = amt
        bank_dt = dt

        if variance_type == "fee":
            bank_amt = round(amt - rng.uniform(1.0, 5.0), 2)
        elif variance_type == "delay":
            bank_dt = dt + pd.Timedelta(days=int(rng.choice([1, 2])))

        is_evil_twin = random.random() < EVIL_TWIN_RATE
        if is_evil_twin:
            bank_ref = ref[:-2] + "??"  # force the real counterpart's reference to be corrupted
            evil_twin_rows.append({
                "bank_id": f"BNK-DUP-{i}",
                "date": dt,
                "amount": amt,
                "entity": entity,
                "reference": ref,  # the decoy gets the clean, uncorrupted reference
                "_truth_id": None,
            })
        else:
            bank_ref = ref if random.random() > 0.1 else ref[:-2] + "??"

        bank_data.append({
            "bank_id": f"BNK-{5000 + i}",
            "date": bank_dt,
            "amount": bank_amt,
            "entity": entity,
            "reference": bank_ref,
            "_truth_id": truth_id,
        })

    bank_data.extend(evil_twin_rows)

    def _random_amount():
        return random.choice(recurring_pool) if random.random() < 0.3 else round(rng.uniform(100.0, 2000.0), 2)

    matched_ledger_rows = ledger_data[:num_matches]  # source pool for decoy cloning below

    def _near_duplicate_ref(source_ref):
        # A single-character-off copy of a real reference -- the kind of thing
        # that happens when a vendor or payroll system resubmits/duplicates a
        # transaction. Genuinely almost indistinguishable from the real one on
        # every feature, which is realistic: some reconciliation cases really
        # are this ambiguous, and a trustworthy accuracy number has to be able
        # to reflect that rather than pretending every case is a clean win.
        chars = list(str(source_ref))
        idx = random.randrange(len(chars))
        chars[idx] = random.choice(string.ascii_uppercase + string.digits)
        return ''.join(chars)

    for i in range(batch_size - num_matches):
        # ~40% of "noise" entries are decoys: they deliberately clone the amount,
        # date, and entity of an unrelated real transaction (a duplicate charge, a
        # resubmitted invoice, a second payroll run for the same amount, etc).
        # Combined with the narrow per-entity reference range above, these end up
        # looking almost as plausible a match as the real counterpart, so the
        # matcher can no longer get a perfect score just by checking any single
        # field -- which is what makes "Verified Accuracy" a meaningful,
        # non-trivial number instead of a guaranteed 100% every run.
        if matched_ledger_rows and random.random() < 0.4:
            clone = random.choice(matched_ledger_rows)
            l_date, l_amount, l_entity = clone["date"], clone["amount"], clone["entity"]
            l_ref = _near_duplicate_ref(clone["reference"]) if random.random() < 0.35 else _make_ref(l_entity)
        else:
            l_date, l_amount, l_entity = rng.choice(dates), _random_amount(), random.choice(entities)
            l_ref = _make_ref(l_entity)

        ledger_data.append({
            "internal_id": f"TX-{9000 + i}",
            "date": l_date,
            "amount": l_amount,
            "entity": l_entity,
            "reference": l_ref,
            "_truth_id": None,
        })

        if matched_ledger_rows and random.random() < 0.4:
            clone = random.choice(matched_ledger_rows)
            b_date, b_amount, b_entity = clone["date"], clone["amount"], clone["entity"]
            b_ref = _near_duplicate_ref(clone["reference"]) if random.random() < 0.35 else _make_ref(b_entity)
        else:
            b_date, b_amount, b_entity = rng.choice(dates), _random_amount(), random.choice(entities)
            b_ref = _make_ref(b_entity)

        bank_data.append({
            "bank_id": f"BNK-{9000 + i}",
            "date": b_date,
            "amount": b_amount,
            "entity": b_entity,
            "reference": b_ref,
            "_truth_id": None,
        })

    df_ledger = pd.DataFrame(ledger_data).sample(frac=1, random_state=seed % (2**32)).reset_index(drop=True)
    df_bank = pd.DataFrame(bank_data).sample(frac=1, random_state=(seed + 1) % (2**32)).reset_index(drop=True)
    return df_ledger, df_bank


# FEATURE  of EXTRACTION & ML TRAINING

def reference_similarity(ref_a, ref_b):
    return SequenceMatcher(None, str(ref_a), str(ref_b)).ratio()

def build_feature_matrices(df_ledger, df_bank):
    """
    Constructs a 3D grid of feature matrices across all Ledger x Bank combinations.
    Outputs feature matrices for: amount diff, date diff, entity match, ref similarity.
    """
    amounts_l = df_ledger['amount'].to_numpy(dtype=float)[:, None]
    amounts_b = df_bank['amount'].to_numpy(dtype=float)[None, :]
    amt_diff = np.abs(amounts_l - amounts_b)
    amt_ratio = amt_diff / np.maximum(amounts_l, 1.0)

    dates_l = df_ledger['date'].to_numpy().astype('datetime64[D]')[:, None]
    dates_b = df_bank['date'].to_numpy().astype('datetime64[D]')[None, :]
    date_diff = np.abs((dates_l - dates_b).astype('timedelta64[D]').astype(int))

    entities_l = df_ledger['entity'].to_numpy()[:, None]
    entities_b = df_bank['entity'].to_numpy()[None, :]
    entity_match = (entities_l == entities_b).astype(float)

    refs_l = df_ledger['reference'].astype(str).tolist()
    refs_b = df_bank['reference'].astype(str).tolist()
    if _HAS_RAPIDFUZZ:
        ref_sim = rf_process.cdist(refs_l, refs_b, scorer=fuzz.ratio) / 100.0
    else:
        ref_sim = np.array([[reference_similarity(a, b) for b in refs_b] for a in refs_l])

    return amt_diff, amt_ratio, date_diff, entity_match, ref_sim

@st.cache_resource
def train_ml_model():
    """
    Generates synthetic historical data, creates training pairs (true matches = 1, false = 0),
    and fits a Scikit-Learn RandomForestClassifier.
    """
    df_ledger, df_bank = generate_synthetic_batch(batch_size=150, noise_ratio=0.2, seed=101)
    amt_diff, amt_ratio, date_diff, entity_match, ref_sim = build_feature_matrices(df_ledger, df_bank)
    
    n_l, n_b = len(df_ledger), len(df_bank)
    X_list = []
    y_list = []

    for i in range(n_l):
        for j in range(n_b):
            feat = [amt_diff[i, j], amt_ratio[i, j], date_diff[i, j], entity_match[i, j], ref_sim[i, j]]
            l_truth = df_ledger.iloc[i]['_truth_id']
            b_truth = df_bank.iloc[j]['_truth_id']
            is_match = 1 if (l_truth is not None and l_truth == b_truth) else 0
            
            X_list.append(feat)
            y_list.append(is_match)

    X = pd.DataFrame(X_list, columns=['amt_diff', 'amt_ratio', 'date_diff', 'entity_match', 'ref_sim'])
    y = np.array(y_list)

    # Train Scikit-Learn Model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model


#
# RECONCILIATION AGENT CORE ENGINE (ML-POWERED)
class MLReconciliationAgent:
    def __init__(self, model):
        self.model = model

    def _predict_score_matrix(self, df_ledger, df_bank):
        amt_diff, amt_ratio, date_diff, entity_match, ref_sim = build_feature_matrices(df_ledger, df_bank)
        n_l, n_b = len(df_ledger), len(df_bank)
        
        # Flatten pairs to pass through sklearn model
        features = np.column_stack([
            amt_diff.ravel(),
            amt_ratio.ravel(),
            date_diff.ravel(),
            entity_match.ravel(),
            ref_sim.ravel()
        ])
        
        # Get probability of class 1 (Is Match)
        probs = self.model.predict_proba(features)[:, 1]
        return probs.reshape(n_l, n_b)

    def run_reconciliation(self, df_ledger, df_bank, match_threshold=0.75):
        score_matrix = self._predict_score_matrix(df_ledger, df_bank)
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
        exc_ledger['Reason'] = "Unmatched Internal Ledger Entry"

        exc_bank = df_bank.iloc[sorted(unmatched_bank_idx)].copy()
        exc_bank['Reason'] = "Unmatched Bank Entry"

        total = len(df_ledger)
        match_rate = (len(matched_pairs) / total) * 100 if total > 0 else 0.0
        precision = (correct_count / len(matched_pairs)) * 100 if matched_pairs else 0.0

        return pd.DataFrame(matched_pairs), exc_ledger, exc_bank, match_rate, precision



# STREAMLIT USER INTERFACE
st.title("⚡ FinOps Reconciliation Agent")
st.markdown(
    "Verification Engine"
)


# Train ML model on startup
clf_model = train_ml_model()

st.sidebar.header("Agent Parameters")
batch_size = st.sidebar.slider("Batch Record Count", min_value=50, max_value=200, value=65, step=5)
noise_level = st.sidebar.slider("Synthetic Anomaly Ratio", min_value=0.05, max_value=0.50, value=0.20, step=0.05)
confidence_threshold = st.sidebar.slider("Match Confidence Threshold", min_value=0.50, max_value=0.95, value=0.75, step=0.01)

if st.button("▶ Run ML Reconciliation Loop", type="primary"):
    with st.spinner("Generating sources & evaluating model predictions..."):
        df_ledger, df_bank = generate_synthetic_batch(batch_size=batch_size, noise_ratio=noise_level)

        agent = MLReconciliationAgent(clf_model)
        df_matched, exc_ledger, exc_bank, match_rate, precision = agent.run_reconciliation(
            df_ledger, df_bank, match_threshold=confidence_threshold
        )

    st.markdown("### 📊 ML Performance Summary")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Batch Records", len(df_ledger))
    col2.metric("Successfully Matched", len(df_matched))
    col3.metric("Unresolved Exceptions", len(exc_ledger) + len(exc_bank))
    col4.metric("Match Rate (coverage)", f"{match_rate:.1f}%")
    col5.metric("Verified Accuracy", f"{precision:.1f}%")

    st.divider()

    tab1, tab2, tab3 = st.tabs(["✅ Matched Records Loop", "🚨 Unresolved Exceptions", "📥 Raw Source Batches"])

    with tab1:
        st.subheader("Automated Settlement Matches")
        if not df_matched.empty:
            wrong = (df_matched["Verified Correct"] != "✅").sum()
            if wrong > 0:
                st.warning(f"{wrong} matched pair(s) scored above threshold but do NOT match the ground-truth counterpart.")
            st.dataframe(df_matched, use_container_width=True)
        else:
            st.info("No records matched the confidence threshold.")

    with tab2:
        st.subheader("Exception Reporting")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"**Ledger Side Exceptions ({len(exc_ledger)})**")
            if not exc_ledger.empty:
                st.dataframe(exc_ledger[['internal_id', 'date', 'amount', 'entity', 'reference', 'Reason']], use_container_width=True)
            else:
                st.success("No unmatched ledger entries.")

        with col_b:
            st.markdown(f"**Bank Side Exceptions ({len(exc_bank)})**")
            if not exc_bank.empty:
                st.dataframe(exc_bank[['bank_id', 'date', 'amount', 'entity', 'reference', 'Reason']], use_container_width=True)
            else:
                st.success("No unmatched bank entries.")

    with tab3:
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**Internal Ledger Feed**")
            st.dataframe(df_ledger.drop(columns=['_truth_id']), use_container_width=True)
        with col_r:
            st.markdown("**External Bank Feed**")
            st.dataframe(df_bank.drop(columns=['_truth_id']), use_container_width=True)
            
