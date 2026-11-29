"""
Comprehensive Dataset Cleaning Pipeline for KCC Q&A Data
"""
import pandas as pd
import re
import joblib
from collections import Counter

# ============================================================
# CONFIGURATION
# ============================================================
INPUT_CSV = 'datasetsQueries/Question-Answer/questionsv4kaggle.csv'
OUTPUT_CSV = 'datasetsQueries/Question-Answer/questionsv4kaggle_cleaned.csv'
REPORT_TXT = 'datasetsQueries/Question-Answer/cleaning_report.txt'

# Agricultural crop keywords (for filtering relevant entries)
CROP_KEYWORDS = {
    # Cereals
    'wheat', 'paddy', 'rice', 'maize', 'corn', 'barley', 'sorghum', 'millet', 'ragi', 'bajra', 'jowar',
    # Pulses
    'gram', 'chickpea', 'pigeonpea', 'arhar', 'tur', 'moong', 'mung', 'urad', 'blackgram', 'lentil', 'masoor', 'pea', 'beans', 'dolicos', 'lobia', 'cowpea',
    # Oilseeds
    'mustard', 'rapeseed', 'groundnut', 'peanut', 'sesame', 'til', 'sunflower', 'safflower', 'niger', 'castor', 'linseed', 'soybean', 'soya',
    # Commercial crops
    'cotton', 'kapas', 'sugarcane', 'ganna', 'jute', 'mesta', 'tobacco',
    # Vegetables
    'potato', 'aloo', 'onion', 'pyaz', 'tomato', 'tamatar', 'brinjal', 'baingan', 'eggplant', 'okra', 'bhindi', 'ladyfinger', 
    'cabbage', 'cauliflower', 'carrot', 'gajar', 'radish', 'mooli', 'spinach', 'palak', 'fenugreek', 'methi', 'coriander', 'dhania',
    'bottle gourd', 'lauki', 'bitter gourd', 'karela', 'ridge gourd', 'turai', 'pointed gourd', 'parwal', 'pumpkin', 'petha',
    'cucumber', 'kheera', 'beans', 'peas', 'capsicum', 'shimla mirch', 'chilli', 'mirch', 'ginger', 'adrak', 'garlic', 'lehsun', 'turmeric', 'haldi',
    # Fruits
    'mango', 'aam', 'banana', 'kela', 'papaya', 'pomegranate', 'anar', 'guava', 'amrood', 'citrus', 'orange', 'santra', 'lime', 'lemon', 'nimbu',
    'grapes', 'angoor', 'apple', 'seb', 'litchi', 'sapota', 'chiku', 'custard apple', 'sitaphal', 'jackfruit', 'kathal', 'pineapple', 'ananas',
    # Spices/Plantation
    'coconut', 'arecanut', 'supari', 'cashew', 'pepper', 'cardamom', 'clove', 'cinnamon', 'nutmeg',
    # General
    'crop', 'crops', 'farm', 'field', 'khet', 'fasal', 'vegetable', 'fruit', 'seed', 'seeds', 'variety', 'varieties',
    'fertilizer', 'fertiliser', 'urea', 'dap', 'ssp', 'mop', 'npk', 'manure', 'compost', 'fym', 'vermicompost', 'biofertilizer',
    'pesticide', 'insecticide', 'fungicide', 'herbicide', 'weedicide', 'pest', 'disease', 'insect', 'weed', 'weeds',
    'irrigation', 'water', 'sinchai', 'drainage', 'soil', 'mriti', 'ph', 'salinity', 'alkalinity',
    'sowing', 'planting', 'transplanting', 'harvest', 'harvesting', 'yield', 'production', 'cultivation', 'package of practices',
    'seed treatment', 'seed rate', 'spacing', 'rotation', 'intercropping', 'mulching',
    'borer', 'bollworm', 'aphid', 'whitefly', 'thrips', 'jassid', 'hopper', 'mealybug', 'scale', 'mite', 'nematode', 'termite',
    'blight', 'rot', 'wilt', 'rust', 'mildew', 'smut', 'spot', 'canker', 'mosaic', 'yellowing', 'leaf curl',
    'kisan credit card', 'kcc', 'crop insurance', 'pmfby', 'pm kisan', 'subsidy', 'scheme', 'yojana', 'loan',
    'mandi', 'market', 'price', 'bhav', 'procurement', 'msp', 'storage', 'warehouse', 'cold storage',
    'soil health card', 'shc', 'organic farming', 'natural farming', 'zerobudget', 'zbf',
}

# Non-agricultural terms to exclude
EXCLUDE_KEYWORDS = {
    'fish', 'fishes', 'fishery', 'aquaculture', 'pond', 'carp', 'catla', 'rohu', 'mrigal', 'chitala', 'pangasius',
    'cow', 'cattle', 'buffalo', 'goat', 'sheep', 'poultry', 'chicken', 'broiler', 'layer', 'egg', 'milk', 'dairy',
    'livestock', 'animal husbandry', 'veterinary', 'vet', 'goat farming', 'poultry farming', 'dairy farming',
    'rabbit', 'quail', 'duck', 'turkey', 'pig', 'piggery',
    'ngo', 'watershed', 'club', 'deshbandhu', 'cachar',
    'preservatives', 'tomato squash', 'benjoic acid', 'sulphar dioxide',
    'training', 'preparation of biomanure', 'approach district agricultural officer',
    'mineral mixture', 'ranmix', 'milkmin', 'gwala', 'cowpea', 'berseem', 'lucern',
    'induced breeding', 'central agricultural university', 'mizoram', 'availibility of quail',
}

def normalize_question(q):
    """Normalize question text for deduplication."""
    if not isinstance(q, str):
        return ''
    q = q.lower().strip()
    # Remove common prefixes
    prefixes = [
        'asking about the ', 'asking about ', 'asked about the ', 'asked about ',
        'query regarding the ', 'query regarding ', 'query related to the ', 'query related to ',
        'want to know about the ', 'want to know about ', 'want to know ',
        'tell me about the ', 'tell me about ', 'tell me ',
        'enquired about the ', 'enquired about ', 'enquiry about the ', 'enquiry about ',
        'enquired the ', 'enquiry the ', 'querry regarding the ', 'querry regarding ',
        'querry about the ', 'querry about ', 'querry to know ', 'querry to ',
        'query to know ', 'query to ', 'query for ', 'query on ', 'query of ',
        'question about the ', 'question about ', 'question on ', 'question of ',
        'wanted to know about the ', 'wanted to know about ', 'wanted to know ',
        'wants to know about the ', 'wants to know about ', 'wants to know ',
        'asking the ', 'asking for the ', 'asking for ', 'asking ',
        'told him about the ', 'told him about ', 'told him ',
        'suggested to ', 'suggested him to ', 'advised him to ', 'advised to ',
        'recommended to ', 'recommended him to ', 'given details about the ', 'given details about ',
        'explained about the ', 'explained about ', 'explained in details about the ', 'explained in details about ',
        'explained in details of the ', 'explained in details of ', 'explain in details about the ', 'explain in details about ',
        'explain the ', 'explain about the ', 'explain about ',
        'tell about the ', 'tell about ',
    ]
    for p in sorted(prefixes, key=len, reverse=True):
        if q.startswith(p):
            q = q[len(p):]
            break
    # Remove trailing punctuation
    q = q.rstrip('?.!')
    # Normalize whitespace
    q = re.sub(r'\s+', ' ', q)
    return q.strip()

def is_agricultural(q, a):
    """Check if Q&A is agricultural/crop-related."""
    text = (str(q) + ' ' + str(a)).lower()
    
    # Must have at least one crop keyword
    has_crop = any(kw in text for kw in CROP_KEYWORDS)
    
    # Must not have exclude keywords (unless also has strong crop context)
    has_exclude = any(kw in text for kw in EXCLUDE_KEYWORDS)
    
    if has_exclude and not has_crop:
        return False
    if not has_crop:
        return False
    return True

def is_low_quality_answer(a):
    """Check if answer is low quality."""
    if not isinstance(a, str):
        return True
    a = a.strip()
    if len(a) < 30:
        return True
    low_patterns = [
        r'^explain in details?\.?$',
        r'^given in details?\.?$',
        r'^explained in details?\.?$',
        r'^suggested in details?\.?$',
        r'^advised in details?\.?$',
        r'^explain details?\.?$',
        r'^given details?\.?$',
        r'^explained details?\.?$',
        r'^details?\.?$',
        r'^transfer.*expert',
        r'^forward.*expert',
        r'^contact.*kvk',
        r'^contact.*expert',
        r'^consult.*officer',
        r'^see details',
        r'^refer to',
        r'^as per.*details',
        r'^details given',
        r'^information given',
        r'^answered in details?',
        r'^explained.*details?',
        r'^told him.*details',
        r'^suggested.*details',
        r'^advised.*details',
        r'^given.*details',
        r'^details.*given',
        r'^provided.*details',
        r'^details.*provided',
    ]
    for pattern in low_patterns:
        if re.search(pattern, a, re.IGNORECASE):
            return True
    # Gibberish: too many special chars
    special_ratio = len(re.findall(r'[?]{2,}|[.]{3,}|[,]{3,}', a)) / max(len(a), 1)
    if special_ratio > 0.1:
        return True
    return False

def clean_answer(a):
    """Clean and improve answer text."""
    if not isinstance(a, str):
        return ''
    a = a.strip()
    # Fix common typos
    replacements = {
        r'\bexplaine?d? in details?\.?\b': '',
        r'\bgiven in details?\.?\b': '',
        r'\bsuggested in details?\.?\b': '',
        r'\badvised in details?\.?\b': '',
        r'\bexplain in details?\.?\b': '',
        r'\bexplained in details?\.?\b': '',
        r'\bdetails?\.?\b': '',
        r'\btold him.*?\.?\b': '',
        r'\bsuggested him.*?\.?\b': '',
        r'\badvised him.*?\b': '',
        r'\brecommended him.*?\b': '',
        r'\bexplained.*?\.?\b': '',
        r'\bdetails given.*?\.?\b': '',
        r'\binformation given.*?\b': '',
        r'\banswered.*?\.?\b': '',
        r'\bquerry\b': 'query',
        r'\bavailibility\b': 'availability',
        r'\bfriut\b': 'fruit',
        r'\bpreperation\b': 'preparation',
        r'\brecommanded\b': 'recommended',
        r'\bseperate\b': 'separate',
        r'\boccurence\b': 'occurrence',
        r'\bdefinately\b': 'definitely',
        r'\bseperate\b': 'separate',
        r'\bfertlizer\b': 'fertilizer',
        r'\bfertiliser\b': 'fertilizer',
        r'\bprogramme\b': 'program',
        r'\bkilo grams?\b': 'kg',
        r'\bkgs?\b': 'kg',
        r'\bkilogram\b': 'kg',
        r'\blitre\b': 'l',
        r'\blitres?\b': 'l',
        r'\bmls?\b': 'ml',
        r'\bgms?\b': 'gm',
        r'\bgrams?\b': 'gm',
        r'\bhectare\b': 'ha',
        r'\bhectares?\b': 'ha',
        r'\bbighas?\b': 'bigha',
        r'\bacre\b': 'acre',
        r'\bacres?\b': 'acre',
        r'\bper cent\b': '%',
        r'\bpercent\b': '%',
        r'\bml\/litre\b': 'ml/l',
        r'\bml\/l\b': 'ml/l',
        r'\bgm\/litre\b': 'gm/l',
        r'\bgm\/l\b': 'gm/l',
        r'\bkg\/ha\b': 'kg/ha',
        r'\bkg\/bigha\b': 'kg/bigha',
        r'\bkg\/acre\b': 'kg/acre',
    }
    for pattern, repl in replacements.items():
        a = re.sub(pattern, repl, a, flags=re.IGNORECASE)
    # Clean up multiple spaces and punctuation
    a = re.sub(r'\s+', ' ', a)
    a = re.sub(r'\.{2,}', '.', a)
    a = re.sub(r',{2,}', ',', a)
    a = re.sub(r'\s+([.,;:])', r'\1', a)
    a = a.strip()
    return a

def main():
    print("Loading dataset...")
    df = pd.read_csv(INPUT_CSV, encoding='utf-8')
    original_count = len(df)
    print(f"Original rows: {original_count}")
    
    report = []
    report.append(f"Original rows: {original_count}")
    
    # Step 1: Remove exact duplicates
    print("\nStep 1: Removing exact duplicates...")
    df = df.drop_duplicates(subset=['questions', 'answers'], keep='first')
    report.append(f"After exact duplicate removal: {len(df)}")
    
    # Step 2: Normalize questions for fuzzy deduplication
    print("Step 2: Normalizing questions...")
    df['norm_question'] = df['questions'].apply(normalize_question)
    
    # Step 3: Keep best answer per normalized question
    print("Step 3: Deduplicating by normalized question...")
    # Score answers by quality (longer, more specific = better)
    def answer_score(a):
        if not isinstance(a, str):
            return 0
        a = a.strip()
        score = len(a)
        # Bonus for specific pesticide/fertilizer mentions
        if re.search(r'\b\d+(\.\d+)?\s*(ml|l|gm|kg|ppm)\b', a, re.IGNORECASE):
            score += 100
        if re.search(r'\b(spray|drench|dust|apply|application)\b', a, re.IGNORECASE):
            score += 50
        if re.search(r'\b(chlorpyrifos|imidacloprid|fipronil|malathion|carbendazim|mancozeb|bavistin|saaf|indofil|dithane|ridomil|tricel|classic|coragen|regent|nuvacron|monocrotophos|carbofuran|furadon|phorate|thiamethoxam|dinotefuran|flubendiamide|rynaxypyr|cartap|quinalphos|profenofos|triazophos|acephate|lambda|cyhalothrin|permethrin|deltamethrin|beta-cyfluthrin)\b', a, re.IGNORECASE):
            score += 200
        if re.search(r'\b(urea|dap|ssp|mop|npk|borax|zinc|ferrous|sulphate|sulphur|zinc sulphate|ferrous sulphate|magnesium|micronutrient)\b', a, re.IGNORECASE):
            score += 150
        # Penalty for low quality
        if is_low_quality_answer(a):
            score -= 1000
        return score
    
    df['answer_score'] = df['answers'].apply(answer_score)
    
    # Keep highest scoring answer per normalized question
    df = df.sort_values('answer_score', ascending=False).drop_duplicates(subset=['norm_question'], keep='first')
    report.append(f"After question deduplication: {len(df)}")
    
    # Step 4: Filter agricultural only
    print("Step 4: Filtering agricultural entries...")
    df['is_agri'] = df.apply(lambda row: is_agricultural(row['questions'], row['answers']), axis=1)
    df = df[df['is_agri']].copy()
    report.append(f"After agricultural filter: {len(df)}")
    
    # Step 5: Remove low quality answers
    print("Step 5: Removing low quality answers...")
    df['is_low_quality'] = df['answers'].apply(is_low_quality_answer)
    low_quality_count = df['is_low_quality'].sum()
    df = df[~df['is_low_quality']].copy()
    report.append(f"Removed low quality answers: {low_quality_count}")
    report.append(f"After quality filter: {len(df)}")
    
    # Step 6: Clean answers
    print("Step 6: Cleaning answers...")
    df['cleaned_answer'] = df['answers'].apply(clean_answer)
    
    # Step 7: Clean questions
    print("Step 7: Cleaning questions...")
    df['cleaned_question'] = df['questions'].apply(lambda x: normalize_question(x))
    # Also remove the prefixes from original
    df['cleaned_question_original'] = df['questions'].apply(lambda x: normalize_question(x))
    
    # Step 8: Final deduplication on cleaned questions
    print("Step 8: Final deduplication...")
    df = df.drop_duplicates(subset=['cleaned_question'], keep='first')
    report.append(f"After final deduplication: {len(df)}")
    
    # Step 9: Select and rename final columns
    print("Step 9: Preparing final output...")
    final_df = pd.DataFrame({
        'questions': df['cleaned_question_original'],
        'answers': df['cleaned_answer']
    })
    
    # Remove any remaining empty
    final_df = final_df[(final_df['questions'].str.strip() != '') & (final_df['answers'].str.strip() != '')]
    report.append(f"Final cleaned rows: {len(final_df)}")
    
    # Save
    final_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')
    print(f"\nSaved cleaned dataset to {OUTPUT_CSV}")
    
    # Generate report
    report.append(f"\nReduction: {original_count} -> {len(final_df)} ({100*len(final_df)/original_count:.1f}% retained)")
    report.append(f"Removed: {original_count - len(final_df)} rows")
    
    with open(REPORT_TXT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    print("\n=== CLEANING REPORT ===")
    for line in report:
        print(line)
    
    # Show samples
    print("\n=== SAMPLE CLEANED ENTRIES ===")
    for idx, row in final_df.head(10).iterrows():
        print(f"Q: {row['questions']}")
        print(f"A: {row['answers'][:150]}...")
        print()

if __name__ == '__main__':
    main()