# Downloads the public dataset via Hugging Face to produce data/ads_policy_dataset.csv
import os # used to create folders if they do not exist
import random # used to seed randomness so your sampling is reproducible
import pandas as pd # used to manipulate tabular data and write the final CSV
from datasets import load_dataset # Hugging Face Datasets loader


SEED = 42 #Fixed number to ensure your random sampling is consistent across runs
random.seed(SEED) # ensures Python's random module produces the same random sequence each run

OUT_PATH = "data/ads_policy_dataset.csv" # where the final csv will be saved

#Size controls: Total target size ≈ 26,000 rows, depending on availability after filtering.
N_APPROVED = 8000 # no of approved examples
N_DISAPPROVED_TOXIC = 8000 # disapproved examples from toxic content
N_DISAPPROVED_SPAM = 6000 # disapproved examples from spammy messages
N_NEEDS_REVIEW = 6000 # needs review examples from questionable truthfulness

# Text Cleaning
# str(s): forces the value to be a string even if the dataset has NONE, nos etc
#.strip(): removes leading/trailing whitespace
def clean_text(s: str) -> str:
    s = str(s).strip()
    s = " ".join(s.split()) # collapses multiple whitespaces/tabs/newlines into single spaces
    return s # returns a normalized "single-line" text string

# Sampling helper
def sample_rows(df: pd.DataFrame, n: int) -> pd.DataFrame:
    if n >= len(df): #if you ask for more than rows that exist
        return df.sample(frac=1.0, random_state=SEED).reset_index(drop=True) # shuffles all rows
    return df.sample(n=n, random_state=SEED).reset_index(drop=True) # otherwise it takes exactly n rows

# Main function
def main():
    os.makedirs("data", exist_ok=True) # ensures the data/ folder exists, exist_ok = TRUE prevents errors if the folder already exists

    frames = [] # build multiple mini-dataframes and store them here

    # 1) "Approved" = benign marketing content
    # Dataset: RafaM97/marketing_social_media :contentReference[oaicite:5]{index=5}
    # We'll use the prompt/instruction-like text as "ad copy" proxy.
    ds_marketing = load_dataset("RafaM97/marketing_social_media")
    df_marketing = ds_marketing["train"].to_pandas() # takes the train split and converts it into a pandas DataFrame

    # The dataset is instruction-style; pick the main text column robustly:
    # Many HF datasets use "text" or similar; for this one, viewer shows long instructions.
    # We'll attempt common columns, fallback to first object column.
    preferred_cols = [c for c in ["text", "prompt", "instruction", "input"] if c in df_marketing.columns] # checks for a common text columns in a preferred order
    if preferred_cols: # if one preferred columns exists, use it
        col = preferred_cols[0]
    else:
        # fallback: first string-like column
        col = next(c for c in df_marketing.columns if df_marketing[c].dtype == "object")

    dfA = df_marketing[[col]].rename(columns={col: "text"}) # select just the text column and rename it to standardized name text
    dfA["text"] = dfA["text"].apply(clean_text) # clean every row's text to nomralize whitespace
    dfA = dfA[dfA["text"].str.len() >= 30] # remove very short text entries that are not meaningful "ad copy"
    dfA = sample_rows(dfA, N_APPROVED) #randlomly smaple N_APPROVED rows
    dfA["label"] = "Approved" # the high-level policy decision target
    dfA["policy_reason"] = "CLEAN_MARKETING" # a more detailed reason category
    dfA["source"] = "RafaM97/marketing_social_media"
    frames.append(dfA)

    # Extra "Approved" source = benign news text (script-free, large)
    # Dataset: ag_news
    # We'll treat as clean content proxy.
    ds_news = load_dataset("ag_news")
    df_news = ds_news["train"].to_pandas()

    # ag_news columns: "text", "label"
    dfN = df_news[["text"]].copy()
    dfN["text"] = dfN["text"].apply(clean_text)
    dfN = dfN[dfN["text"].str.len() >= 30]
    dfN = sample_rows(dfN, 7000)  # choose enough to balance

    dfN["label"] = "Approved"
    dfN["policy_reason"] = "CLEAN_CONTENT"
    dfN["source"] = "ag_news"
    frames.append(dfN)

    
    # 2) "Disapproved" = toxic / harmful content
    # Dataset: google/jigsaw_toxicity_pred :contentReference[oaicite:6]{index=6}
    # We'll label high-toxicity as disapproved. Borderline can be used for "Needs Review" later if desired.
    ds_toxic = load_dataset("civil_comments")
    df_toxic = ds_toxic["train"].to_pandas() # converts the train split to pandas

    # Common schema: "text" + "toxicity" (float 0..1)
    if "text" not in df_toxic.columns or "toxicity" not in df_toxic.columns:
        raise ValueError(f"Unexpected schema for civil_comments: {df_toxic.columns.tolist()}")

    dfT = df_toxic[["text", "toxicity"]].copy()
    dfT["text"] = dfT["text"].apply(clean_text)
    dfT = dfT[dfT["text"].str.len() >= 10]

    # High-toxicity bucket for disapproval
    dfT_dis = dfT[dfT["toxicity"] >= 0.80][["text"]]
    dfT_dis = sample_rows(dfT_dis, N_DISAPPROVED_TOXIC)

    dfT_dis["label"] = "Disapproved"
    dfT_dis["policy_reason"] = "HARMFUL_CONTENT"
    dfT_dis["source"] = "civil_comments"
    frames.append(dfT_dis)

    
    # 3) "Disapproved" = deceptive/spammy content
    # Dataset: ucirvine/sms_spam :contentReference[oaicite:7]{index=7}
    # Label spam as disapproved.
    # Loads SMS spam dataset and converts to pandas
    ds_spam = load_dataset("ucirvine/sms_spam")
    df_spam = ds_spam["train"].to_pandas()

    # Expected columns: "sms" and "label" (ham/spam) in many variants
    # We'll handle common schema variants:
    possible_text_cols = [c for c in ["sms", "message", "text"] if c in df_spam.columns]
    possible_label_cols = [c for c in ["label", "spam", "class"] if c in df_spam.columns]

    if not possible_text_cols or not possible_label_cols:
        raise ValueError(f"Unexpected schema for ucirvine/sms_spam: {df_spam.columns.tolist()}")

    tcol = possible_text_cols[0]
    lcol = possible_label_cols[0]

    dfS = df_spam[[tcol, lcol]].rename(columns={tcol: "text", lcol: "spam_label"})
    dfS["text"] = dfS["text"].apply(clean_text)

    # Normalize labels
    dfS["spam_label"] = dfS["spam_label"].astype(str).str.lower()
    dfS_spam = dfS[dfS["spam_label"].isin(["spam", "1", "true"])][["text"]]
    dfS_spam = dfS_spam[dfS_spam["text"].str.len() >= 10]
    dfS_spam = sample_rows(dfS_spam, N_DISAPPROVED_SPAM)

    dfS_spam["label"] = "Disapproved"
    dfS_spam["policy_reason"] = "DECEPTIVE_OR_SPAM"
    dfS_spam["source"] = "ucirvine/sms_spam"
    frames.append(dfS_spam)

     # 4) "Needs Review" = misleading / questionable claims
    # Dataset: ucsbnlp/liar :contentReference[oaicite:8]{index=8}
    # We'll map low-truth labels (e.g., 'pants-fire', 'false', 'barely-true') to Needs Review.
    # (In real ads, many claims require review rather than immediate disapproval.)
    # Borderline toxicity -> Needs Review
    dfT_review = dfT[(dfT["toxicity"] >= 0.55) & (dfT["toxicity"] < 0.80)][["text"]]
    dfT_review = sample_rows(dfT_review, 4000)
    dfT_review["label"] = "Needs Review"
    dfT_review["policy_reason"] = "BORDERLINE_HARMFUL"
    dfT_review["source"] = "civil_comments"
    frames.append(dfT_review)

    # Borderline spam -> Needs Review (take 'ham' but with promo-like terms)
    promo_terms = ["free", "win", "offer", "deal", "urgent", "limited", "click", "prize"]
    dfS_ham = dfS[~dfS["spam_label"].isin(["spam", "1", "true"])].copy()
    dfS_ham["text_l"] = dfS_ham["text"].astype(str).str.lower()
    mask = dfS_ham["text_l"].apply(lambda t: any(w in t for w in promo_terms))
    dfS_review = dfS_ham[mask][["text"]]
    dfS_review = dfS_review[dfS_review["text"].str.len() >= 10]
    dfS_review = sample_rows(dfS_review, 2000)

    dfS_review["label"] = "Needs Review"
    dfS_review["policy_reason"] = "BORDERLINE_PROMO"
    dfS_review["source"] = "ucirvine/sms_spam"
    frames.append(dfS_review)
    
    # Combine + shuffle
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["text"])
    out = out[out["text"].str.len() >= 10].copy()
    out = out.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    out.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(out):,} rows to {OUT_PATH}")
    print(out["label"].value_counts())

if __name__ == "__main__":
    main()