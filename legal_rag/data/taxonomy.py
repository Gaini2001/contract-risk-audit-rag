"""CUAD category taxonomy and legal synonyms."""

from typing import Dict, List

# 41 CUAD categories grouped by semantic role (from §2.2 of plan)
CATEGORY_GROUPS = {
    "identity": [
        "Document Name",
        "Parties",
        "Agreement Date",
        "Effective Date",
        "Expiration Date",
        "Renewal Term",
        "Notice Period To Terminate Renewal",
    ],
    "governing_framework": [
        "Governing Law",
        "Anti-Assignment",
        "Change Of Control",
    ],
    "restrictive_covenants": [
        "Competitive Restriction Exception",
        "Non-Compete",
        "Exclusivity",
        "No-Solicit Of Customers",
        "No-Solicit Of Employees",
        "Non-Disparagement",
        "Rofr/Rofo/Rofn",
        "Most Favored Nation",
    ],
    "commercial_terms": [
        "Revenue/Profit Sharing",
        "Price Restrictions",
        "Minimum Commitment",
        "Volume Restriction",
        "Post-Termination Services",
    ],
    "termination": [
        "Termination For Convenience",
    ],
    "ip": [
        "Ip Ownership Assignment",
        "Joint Ip Ownership",
        "License Grant",
        "Non-Transferable License",
        "Affiliate License-Licensor",
        "Affiliate License-Licensee",
        "Irrevocable Or Perpetual License",
        "Unlimited/All-You-Can-Eat-License",
        "Source Code Escrow",
    ],
    "risk_allocation": [
        "Cap On Liability",
        "Uncapped Liability",
        "Liquidated Damages",
        "Warranty Duration",
        "Insurance",
        "Covenant Not To Sue",
        "Third Party Beneficiary",
    ],
    "compliance": [
        "Audit Rights",
    ],
}

# Flat list of all 41 categories (normalized from CUAD master_clauses.csv)
ALL_CATEGORIES = [
    category
    for categories in CATEGORY_GROUPS.values()
    for category in categories
]

assert len(ALL_CATEGORIES) == 41, f"Expected 41 categories, got {len(ALL_CATEGORIES)}"


def get_category_group(category: str) -> str:
    """Get the group name for a category."""
    for group, categories in CATEGORY_GROUPS.items():
        if category in categories:
            return group
    raise ValueError(f"Unknown category: {category}")


# Legal synonyms for query expansion (deterministic, free) — §5.2.2
# Expansion feeds BM25 query only, not dense query
LEGAL_SYNONYMS: Dict[str, List[str]] = {
    "indemnify": ["hold harmless", "indemnification", "defend and indemnify"],
    "rofr": ["right of first refusal", "first refusal"],
    "rofo": ["right of first offer"],
    "mfn": ["most favored nation", "most favoured customer", "best pricing"],
    "noncompete": ["non-compete", "restrictive covenant", "shall not compete"],
    "non-compete": ["noncompete", "restrictive covenant", "shall not compete"],
    "cap on liability": [
        "limitation of liability",
        "aggregate liability shall not exceed",
        "maximum liability",
        "liability cap",
    ],
    "change of control": [
        "change in control",
        "merger, consolidation",
        "sale of all or substantially all",
    ],
    "termination for convenience": [
        "terminate without cause",
        "terminate at will",
        "upon written notice, terminate",
    ],
    "governing law": [
        "governed by and construed in accordance with",
        "choice of law",
    ],
    "assignment": [
        "anti-assignment",
        "shall not assign",
        "assign or transfer",
    ],
    "escrow": [
        "source code escrow",
        "escrow agent",
        "deposit materials",
    ],
    "liquidated damages": [
        "stipulated damages",
        "penalty",
    ],
    "audit": [
        "audit rights",
        "right to inspect",
        "books and records",
    ],
    "warranty": [
        "warranty duration",
        "representation and warranty",
        "breach of warranty",
    ],
    "insurance": [
        "insurance requirement",
        "insured party",
        "policy limits",
    ],
    "ip ownership": [
        "intellectual property ownership",
        "patent ownership",
        "copyright ownership",
    ],
    "license grant": [
        "licensed material",
        "grant of license",
        "sublicense",
    ],
    "renewal": [
        "renewal term",
        "automatic renewal",
        "renew",
    ],
    "termination": [
        "terminate",
        "expiration",
        "end of term",
    ],
    "confidential": [
        "confidential information",
        "trade secret",
        "proprietary",
    ],
    "force majeure": [
        "act of god",
        "unforeseeable circumstances",
        "force majeure event",
    ],
    "indemnification": ["indemnify", "hold harmless", "defend"],
}


def expand_query_synonyms(query: str) -> List[str]:
    """Expand a query with legal synonyms."""
    query_lower = query.lower()
    expansions = []

    for term, synonyms in LEGAL_SYNONYMS.items():
        if term in query_lower:
            expansions.extend(synonyms)

    return expansions
