import pandas as pd
import torch
import re
from transformers import pipeline


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_CSV = "data/complaints.csv"
OUTPUT_CSV = "data/zero_shot_categorized.csv"
LOW_CONFIDENCE_CSV = "data/zero_shot_low_confidence.csv"

TEXT_COLUMN = "Customer Complaint"

CONFIDENCE_THRESHOLD = 0.45


# ============================================================
# 2. CATEGORIES
# ============================================================

CATEGORIES = [
    "Account",
    "Billing / Payment",
    "Cancellation",
    "Customer Support",
    "Equipment / Router",
    "Installation",
    "Internet / Connectivity",
    "Other",
    "Service / Plan"
]


# ============================================================
# 3. ZERO-SHOT CATEGORY DESCRIPTIONS
# ============================================================

CATEGORY_DESCRIPTIONS = {

    "Account":
        "customer account access, login, account information, "
        "account details, or account changes",

    "Billing / Payment":
        "billing, payment, charges, fees, refunds, overcharges, "
        "incorrect bills, or money charged to the customer",

    "Cancellation":
        "canceling, terminating, closing, discontinuing, or stopping "
        "an internet or service subscription",

    "Customer Support":
        "problems getting help from customer service, support representatives, "
        "customer complaints about support, or support refusing to help",

    "Equipment / Router":
        "problems with a router, modem, Wi-Fi equipment, hardware, "
        "or physical internet equipment",

    "Installation":
        "new internet installation, setting up a new connection, "
        "installation appointment, technician installation, or technician setup",

    "Internet / Connectivity":
        "internet outages, slow internet, disconnections, no internet, "
        "connection problems, or internet speed problems",

    "Service / Plan":
        "changing, upgrading, downgrading, or understanding an internet "
        "service plan, plan features, data limits, or service options",

    "Other":
        "a complaint that does not clearly belong to another category"
}


# ============================================================
# 4. STRONG INTENT PATTERNS
# ============================================================

# These are NOT just single-word keyword matches.
# They are patterns that indicate a strong customer intent.

INTENT_PATTERNS = {

    "Installation": [

        r"\bneed\b.*\binstall",
        r"\bwant\b.*\binstall",
        r"\binstall\b.*\b(internet|service|connection)",
        r"\binstallation\b",
        r"\btechnician\b.*\binstall",
        r"\btechnician\b.*\bsetup",
        r"\bsetup\b.*\bnew\b.*\b(internet|connection|service)",
        r"\bset up\b.*\bnew\b.*\b(internet|connection|service)",
        r"\bnew connection\b.*\b(install|setup)",
        r"\binstallation appointment\b"
    ],

    "Cancellation": [

        r"\bcancel\b.*\b(service|internet|account|subscription)",
        r"\bcancel\b.*\bmy\b",
        r"\bw[a]nt\b.*\bcancel",
        r"\bw[a]nt\b.*\bterminate",
        r"\bw[a]nt\b.*\bclose\b.*\baccount",
        r"\bterminate\b.*\bservice",
        r"\bterminate\b.*\binternet",
        r"\bdisconnect\b.*\bservice",
        r"\bdiscontinue\b.*\bservice",
        r"\bstop\b.*\bservice"
    ],

    "Service / Plan": [

        r"\bchange\b.*\bplan",
        r"\bchange\b.*\bpackage",
        r"\bswitch\b.*\bplan",
        r"\bupgrade\b.*\bplan",
        r"\bdowngrade\b.*\bplan",
        r"\bupgrade\b.*\bservice",
        r"\bdowngrade\b.*\bservice",
        r"\bcurrent plan\b",
        r"\bservice plan\b",
        r"\bplan features\b",
        r"\bdata limit\b",
        r"\bdata cap\b",
        r"\busage cap\b",
        r"\bchange my.*service"
    ],

    "Account": [

        r"\bcannot\b.*\blog\b.*\bin\b.*\baccount",
        r"\bcan't\b.*\blog\b.*\bin\b.*\baccount",
        r"\bunable\b.*\blog\b.*\bin\b.*\baccount",
        r"\baccount\b.*\blogin",
        r"\baccount\b.*\baccess",
        r"\baccount information\b",
        r"\baccount details\b",
        r"\baccount changed\b",
        r"\baccount information changed\b"
    ],

    "Billing / Payment": [

        r"\bcharged\b",
        r"\bcharge\b",
        r"\bbilling\b",
        r"\bbill\b",
        r"\bpayment\b",
        r"\bpaid\b",
        r"\bovercharged\b",
        r"\bovercharge\b",
        r"\brefund\b",
        r"\bfee\b",
        r"\bfees\b",
        r"\bmonthly bill\b",
        r"\bdouble charge\b",
        r"\bcharged twice\b"
    ],

    "Customer Support": [

        r"\bcustomer support\b",
        r"\bcustomer service\b",
        r"\bsupport representative\b",
        r"\bsupport agent\b",
        r"\brepresentative\b.*\bhelp",
        r"\bsupport\b.*\bhelp",
        r"\bcontacted\b.*\bsupport",
        r"\bcalled\b.*\bsupport",
        r"\brefused\b.*\bhelp",
        r"\bnobody\b.*\bhelp"
    ],

    "Equipment / Router": [

        r"\brouter\b",
        r"\bmodem\b",
        r"\bequipment\b",
        r"\bhardware\b",
        r"\bwi[- ]?fi\b.*\bdevice",
        r"\brouter\b.*\brestart",
        r"\brouter\b.*\bnot working",
        r"\bmodem\b.*\bnot working",
        r"\bequipment\b.*\breturn"
    ]
}


# ============================================================
# 5. PREPARE PATTERNS
# ============================================================

def normalize_text(text):

    text = str(text).lower()

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def find_strong_intent(text):

    text = normalize_text(text)

    matches = []

    for category, patterns in INTENT_PATTERNS.items():

        for pattern in patterns:

            if re.search(pattern, text):

                matches.append(category)

                break

    return matches


# ============================================================
# 6. LOAD ZERO-SHOT MODEL
# ============================================================

print("\nLoading zero-shot model...")

if torch.cuda.is_available():

    device = 0

    print("Using GPU")

else:

    device = -1

    print("Using CPU")


classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    device=device
)

print("Zero-shot model loaded!")


# ============================================================
# 7. ZERO-SHOT FUNCTION
# ============================================================

def zero_shot_predict(text):

    result = classifier(
        text,
        candidate_labels=[
            CATEGORY_DESCRIPTIONS[c]
            for c in CATEGORIES
        ],
        multi_label=False
    )

    description_to_category = {
        CATEGORY_DESCRIPTIONS[c]: c
        for c in CATEGORIES
    }

    best_description = result["labels"][0]

    best_category = description_to_category[
        best_description
    ]

    confidence = result["scores"][0]

    return best_category, confidence


# ============================================================
# 8. FINAL CLASSIFICATION
# ============================================================

def classify_complaint(text):

    text = normalize_text(text)

    # --------------------------------------------------------
    # FIRST: Check strong specific intents
    # --------------------------------------------------------

    strong_matches = find_strong_intent(text)


    # --------------------------------------------------------
    # If exactly ONE strong intent exists,
    # trust that category.
    # --------------------------------------------------------

    if len(strong_matches) == 1:

        category = strong_matches[0]

        return (
            category,
            1.00,
            "RULE",
            "Strong intent detected"
        )


    # --------------------------------------------------------
    # If multiple strong intents exist,
    # use zero-shot to resolve them.
    # --------------------------------------------------------

    if len(strong_matches) > 1:

        descriptions = [
            CATEGORY_DESCRIPTIONS[c]
            for c in strong_matches
        ]

        result = classifier(
            text,
            candidate_labels=descriptions,
            multi_label=False
        )

        description_to_category = {
            CATEGORY_DESCRIPTIONS[c]: c
            for c in strong_matches
        }

        best_description = result["labels"][0]

        category = description_to_category[
            best_description
        ]

        confidence = result["scores"][0]

        return (
            category,
            confidence,
            "RULE + ZERO-SHOT",
            "Multiple strong intents"
        )


    # --------------------------------------------------------
    # SECOND: No strong rule
    # Use zero-shot classification.
    # --------------------------------------------------------

    category, confidence = zero_shot_predict(text)


    # --------------------------------------------------------
    # THIRD: Low confidence = Other
    # --------------------------------------------------------

    if confidence < CONFIDENCE_THRESHOLD:

        return (
            "Other",
            confidence,
            "ZERO-SHOT",
            "Low confidence"
        )


    return (
        category,
        confidence,
        "ZERO-SHOT",
        "Normal zero-shot prediction"
    )


# ============================================================
# 9. TEST EXAMPLES
# ============================================================

TEST_COMPLAINTS = [

    "My internet keeps disconnecting every few minutes.",

    "I was charged twice for my monthly bill.",

    "I want to cancel my internet service.",

    "My router keeps restarting.",

    "I need a technician to install my internet.",

    "I cannot log into my customer account.",

    "I have contacted customer support several times.",

    "I want to change my current internet plan.",

    "My internet has been completely unavailable.",

    "I want to terminate my service at the end of this month.",

    "Please send someone to install my new connection.",

    "Why did my monthly bill increase?"
]


print("\n")
print("=" * 75)
print("TESTING CLASSIFIER")
print("=" * 75)


for complaint in TEST_COMPLAINTS:

    (
        category,
        confidence,
        method,
        reason
    ) = classify_complaint(complaint)


    print("\nComplaint:")
    print(complaint)

    print(
        "Category:",
        category
    )

    print(
        "Confidence:",
        f"{confidence * 100:.2f}%"
    )

    print(
        "Method:",
        method
    )

    print(
        "Reason:",
        reason
    )


# ============================================================
# 10. LOAD CSV
# ============================================================

print("\n")
print("=" * 75)
print("LOADING CSV")
print("=" * 75)


df = pd.read_csv(INPUT_CSV)

print(
    "Total rows:",
    len(df)
)


if TEXT_COLUMN not in df.columns:

    raise ValueError(
        f"Column '{TEXT_COLUMN}' not found."
    )


df = df.dropna(
    subset=[TEXT_COLUMN]
).copy()


# ============================================================
# 11. CLASSIFY ALL COMPLAINTS
# ============================================================

print("\n")
print("=" * 75)
print("CLASSIFYING COMPLAINTS")
print("=" * 75)


categories = []
confidences = []
methods = []
reasons = []


total = len(df)


for index, complaint in enumerate(
    df[TEXT_COLUMN]
):

    (
        category,
        confidence,
        method,
        reason
    ) = classify_complaint(
        complaint
    )


    categories.append(category)

    confidences.append(
        round(
            confidence * 100,
            2
        )
    )

    methods.append(method)

    reasons.append(reason)


    if (index + 1) % 10 == 0:

        print(
            f"Processed {index + 1}/{total}"
        )


# ============================================================
# 12. SAVE RESULTS
# ============================================================

df["Predicted Category"] = categories

df["Confidence"] = confidences

df["Classification Method"] = methods

df["Classification Reason"] = reasons


df.to_csv(
    OUTPUT_CSV,
    index=False
)


# ============================================================
# 13. CATEGORY COUNTS
# ============================================================

print("\n")
print("=" * 75)
print("CATEGORY DISTRIBUTION")
print("=" * 75)


print(
    df[
        "Predicted Category"
    ].value_counts()
)


# ============================================================
# 14. LOW CONFIDENCE RESULTS
# ============================================================

low_confidence = df[
    (
        df["Confidence"]
        < CONFIDENCE_THRESHOLD * 100
    )
].copy()


low_confidence.to_csv(
    LOW_CONFIDENCE_CSV,
    index=False
)


print("\n")
print("=" * 75)
print("LOW CONFIDENCE")
print("=" * 75)


print(
    "Low-confidence rows:",
    len(low_confidence)
)


# ============================================================
# 15. SHOW RESULTS
# ============================================================

print("\n")
print("=" * 75)
print("SAMPLE RESULTS")
print("=" * 75)


print(
    df[
        [
            TEXT_COLUMN,
            "Predicted Category",
            "Confidence",
            "Classification Method"
        ]
    ]
    .head(30)
    .to_string(index=False)
)


# ============================================================
# 16. COMPLETE
# ============================================================

print("\n")
print("=" * 75)
print("COMPLETED")
print("=" * 75)


print(
    "Output:",
    OUTPUT_CSV
)

print(
    "Low confidence:",
    LOW_CONFIDENCE_CSV
)