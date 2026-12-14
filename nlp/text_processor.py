"""
Text Processor for ImpactLensMap NLP Pipeline.

Provides text cleaning, keyword extraction, and basic NLP utilities
for CSR proposal text processing.
"""

import re
from typing import List, Dict


def clean_text(text: str) -> str:
    """Clean and normalize text."""
    if not text or not isinstance(text, str):
        return ""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text.strip())
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,;:!?₹\-/()%]', '', text)
    return text


def extract_numbers(text: str) -> List[int]:
    """Extract all numbers from text."""
    if not text:
        return []
    numbers = re.findall(r'\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b', text)
    return [int(n.replace(',', '').split('.')[0]) for n in numbers if n]


def extract_currency_amounts(text: str) -> List[float]:
    """Extract INR currency amounts from text."""
    if not text:
        return []
    # Match patterns like ₹20,00,000 or INR 2000000 or Rs. 50 lakhs
    patterns = [
        r'(?:₹|INR|Rs\.?)\s*([\d,]+(?:\.\d+)?)\s*(?:crore|cr)',
        r'(?:₹|INR|Rs\.?)\s*([\d,]+(?:\.\d+)?)\s*(?:lakh|lakhs|lac)',
        r'(?:₹|INR|Rs\.?)\s*([\d,]+(?:\.\d+)?)',
    ]
    amounts = []
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for m in matches:
            val = float(m.replace(',', ''))
            if 'crore' in pattern or 'cr' in pattern:
                val *= 10000000
            elif 'lakh' in pattern or 'lac' in pattern:
                val *= 100000
            amounts.append(val)
    return amounts


# Keyword mappings for sector detection
SECTOR_KEYWORDS = {
    "Education": [
        "education", "school", "classroom", "literacy", "student", "teacher",
        "learning", "curriculum", "scholarship", "tuition", "stem", "digital classroom",
        "library", "college", "university", "exam", "pedagogy", "e-learning",
    ],
    "Healthcare": [
        "health", "medical", "hospital", "clinic", "doctor", "patient", "disease",
        "maternal", "child health", "vaccination", "immunization", "dialysis",
        "mental health", "telemedicine", "diagnostic", "nursing", "pharmacy",
    ],
    "Clean Water": [
        "water", "drinking water", "purification", "ro plant", "borewell",
        "rainwater", "harvesting", "fluoride", "sanitation", "sewage",
        "water tank", "pipeline", "handpump", "filtration",
    ],
    "Environment": [
        "environment", "forest", "tree", "plantation", "mangrove", "green",
        "solar", "renewable", "waste", "recycling", "composting", "pollution",
        "climate", "carbon", "miyawaki", "biodiversity", "conservation",
    ],
    "Women Empowerment": [
        "women", "female", "girl", "self-help group", "shg", "empowerment",
        "gender", "domestic violence", "micro-enterprise", "textile", "garment",
        "dairy", "cooperative", "maternal", "financial literacy",
    ],
    "Rural Development": [
        "rural", "village", "agriculture", "farming", "irrigation", "road",
        "infrastructure", "biogas", "sanitation", "connectivity", "electrification",
        "panchayat", "gram", "farmer", "crop", "livestock",
    ],
    "Skill Development": [
        "skill", "vocational", "training", "employment", "job", "livelihood",
        "digital", "computer", "coding", "robotics", "ai", "technician",
        "certification", "iti", "workshop", "e-commerce", "startup",
    ],
}

RISK_KEYWORDS = {
    "high": ["high risk", "challenging", "remote area", "conflict", "difficult terrain",
             "limited access", "security concern", "political instability"],
    "medium": ["moderate risk", "some challenges", "seasonal", "capacity building needed"],
    "low": ["low risk", "established presence", "proven track record", "urban area",
            "good infrastructure", "experienced team"],
}


def detect_sector(text: str) -> str:
    """Detect the most likely CSR sector from text."""
    if not text:
        return "Education"
    
    text_lower = text.lower()
    scores = {}
    
    for sector, keywords in SECTOR_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        scores[sector] = score
    
    if max(scores.values()) == 0:
        return "Education"
    
    return max(scores, key=scores.get)


def detect_risk_level(text: str) -> str:
    """Detect project risk level from text."""
    if not text:
        return "medium"
    
    text_lower = text.lower()
    
    for level in ["high", "low", "medium"]:
        for kw in RISK_KEYWORDS[level]:
            if kw in text_lower:
                return level
    
    return "medium"


def extract_beneficiary_count(text: str) -> int:
    """Extract beneficiary count from text."""
    if not text:
        return 500
    
    # Look for patterns like "500 beneficiaries" or "serving 1,000 students"
    patterns = [
        r'(\d{1,3}(?:,\d{3})*)\s*(?:beneficiar|student|patient|farmer|women|children|families|household|people|youth|individual)',
        r'(?:serving|targeting|reaching|benefiting|impacting)\s*(\d{1,3}(?:,\d{3})*)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return int(match.group(1).replace(',', ''))
    
    # Fallback: look for the largest reasonable number
    numbers = extract_numbers(text)
    reasonable = [n for n in numbers if 50 <= n <= 1000000]
    if reasonable:
        return max(reasonable)
    
    return 500


def extract_location_info(text: str) -> Dict[str, str]:
    """Extract location information from text."""
    # Indian state detection
    states = [
        "Tamil Nadu", "Karnataka", "Kerala", "Maharashtra", "Rajasthan",
        "Uttar Pradesh", "Madhya Pradesh", "Gujarat", "West Bengal",
        "Andhra Pradesh", "Telangana", "Odisha", "Bihar", "Jharkhand",
        "Chhattisgarh", "Assam", "Punjab", "Haryana",
    ]
    
    detected_state = "Tamil Nadu"
    for state in states:
        if state.lower() in text.lower():
            detected_state = state
            break
    
    # Region detection
    region_map = {
        "North": ["north", "delhi", "punjab", "haryana", "rajasthan", "uttar pradesh"],
        "South": ["south", "tamil nadu", "karnataka", "kerala", "andhra", "telangana"],
        "East": ["east", "west bengal", "odisha", "bihar", "jharkhand"],
        "West": ["west", "maharashtra", "gujarat", "goa"],
        "Central": ["central", "madhya pradesh", "chhattisgarh"],
        "Northeast": ["northeast", "assam", "meghalaya", "manipur"],
    }
    
    detected_region = "South"
    text_lower = text.lower()
    for region, keywords in region_map.items():
        if any(kw in text_lower for kw in keywords):
            detected_region = region
            break
    
    return {"state": detected_state, "region": detected_region}
