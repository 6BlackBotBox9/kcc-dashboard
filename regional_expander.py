"""
regional_expander.py — Translates Hinglish (Roman) to English agricultural terms
English + Hinglish only — No Devanagari
"""
import re


class RegionalSynonymExpander:
    def __init__(self, custom_dict: dict = None):
        # Comprehensive Hinglish (Roman) -> English mapping for agricultural domain
        self.roman_map = {
            # ===== CROPS =====
            'gehu': 'wheat', 'gehun': 'wheat', 'gihu': 'wheat', 'gahu': 'wheat',
            'dhan': 'paddy rice', 'chawal': 'paddy rice', 'chaawal': 'paddy rice', 'paddy': 'paddy rice',
            'aalu': 'potato', 'aloo': 'potato', 'alu': 'potato',
            'sarsom': 'mustard', 'sarson': 'mustard', 'sarso': 'mustard', 'rai': 'mustard',
            'kapas': 'cotton', 'kapaas': 'cotton', 'rui': 'cotton', 'cotton': 'cotton',
            'tamatar': 'tomato', 'tamatr': 'tomato', 'tomato': 'tomato',
            'pyaz': 'onion', 'pyaaj': 'onion', 'piaz': 'onion', 'onion': 'onion',
            'makka': 'maize corn', 'makkai': 'maize corn', 'makka': 'maize corn', 'corn': 'maize corn', 'maize': 'maize corn',
            'ganna': 'sugarcane', 'gannaa': 'sugarcane', 'ganne': 'sugarcane', 'ganne ke': 'sugarcane', 
            'gane': 'sugarcane', 'eekh': 'sugarcane', 'sugarcane': 'sugarcane', 'cane': 'sugarcane',
            'chana': 'gram chickpea', 'channa': 'gram chickpea', 'chane': 'gram chickpea', 'gram': 'gram chickpea', 'chickpea': 'gram chickpea',
            'baingan': 'brinjal eggplant', 'bengan': 'brinjal eggplant', 'brinjal': 'brinjal eggplant', 'eggplant': 'brinjal eggplant',
            'bhindi': 'okra ladyfinger', 'bhindee': 'okra ladyfinger', 'okra': 'okra ladyfinger', 'ladyfinger': 'okra ladyfinger',
            'aam': 'mango', 'aam ke': 'mango', 'am': 'mango', 'mango': 'mango',
            'kela': 'banana', 'kele': 'banana', 'banana': 'banana',
            'soyabean': 'soybean', 'soya': 'soybean', 'soybean': 'soybean',
            'mungfali': 'groundnut peanut', 'moongfali': 'groundnut peanut', 'groundnut': 'groundnut peanut', 'peanut': 'groundnut peanut',
            'mirch': 'chilli pepper', 'mirchi': 'chilli pepper', 'chilli': 'chilli pepper', 'chili': 'chilli pepper',
            'anar': 'pomegranate', 'pomegranate': 'pomegranate',
            'seb': 'apple', 'apple': 'apple',
            'angoor': 'grapes', 'grapes': 'grapes',
            'lauki': 'bottle gourd', 'ghiya': 'bottle gourd', 'bottle gourd': 'bottle gourd',
            'karela': 'bitter gourd', 'bitter gourd': 'bitter gourd',
            'turai': 'ridge gourd', 'ridge gourd': 'ridge gourd',
            'parwal': 'pointed gourd', 'pointed gourd': 'pointed gourd',
            'mooli': 'radish', 'radish': 'radish',
            'gajar': 'carrot', 'carrot': 'carrot',
            'palak': 'spinach', 'spinach': 'spinach',
            'methi': 'fenugreek', 'fenugreek': 'fenugreek',
            'dhania': 'coriander', 'coriander': 'coriander',
            'haldi': 'turmeric', 'turmeric': 'turmeric',
            'adrak': 'ginger', 'ginger': 'ginger',
            'lehsun': 'garlic', 'garlic': 'garlic',
            'pyaaz': 'onion', 'onion': 'onion',

            # ===== PESTS / DISEASES =====
            'kida': 'pest insect', 'keeda': 'pest insect', 'keede': 'pest insect', 'kit': 'pest insect',
            'kide': 'pest insect', 'kirra': 'pest insect', 'insect': 'pest insect', 'pest': 'pest insect',
            'bimari': 'disease infection', 'beemari': 'disease infection', 'rog': 'disease', 'disease': 'disease infection',
            'bimaari': 'disease infection', 'illness': 'disease infection',
            'patta': 'leaf', 'patti': 'leaf', 'pattiya': 'leaves', 'pattiyan': 'leaves', 'patte': 'leaves',
            'leaves': 'leaves', 'leaf': 'leaf',
            'phal': 'fruit', 'phool': 'flower', 'jad': 'root', 'tana': 'stem',
            'fruit': 'fruit', 'flower': 'flower', 'root': 'root', 'stem': 'stem',
            'pilapan': 'yellowing', 'peelapan': 'yellowing', 'pila': 'yellow', 'pili': 'yellow',
            'yellowing': 'yellowing', 'yellow': 'yellow',
            'dhabba': 'spot', 'dhabbe': 'spots', 'spots': 'spots', 'spot': 'spot',
            'sundi': 'borer worm', 'sundhi': 'borer worm', 'borer': 'borer worm', 'worm': 'borer worm',
            'fungus': 'fungus blight', 'blight': 'fungus blight', 'mildew': 'fungus blight',
            'rot': 'wilt rot', 'wilt': 'wilt rot', 'uktha': 'wilt rot',
            'aphid': 'aphid', 'whitefly': 'whitefly', 'thrips': 'thrips', 'jassid': 'jassid',
            'hopper': 'hopper', 'mealybug': 'mealybug', 'mealy bug': 'mealybug',
            'caterpillar': 'caterpillar pest', 'cutworm': 'cutworm', 'armyworm': 'armyworm',
            'stem borer': 'stem borer', 'stalk borer': 'stem borer', 'shoot borer': 'shoot borer',
            'fruit borer': 'fruit borer', 'pod borer': 'pod borer', 'bollworm': 'bollworm',
            'weevil': 'weevil', 'pulp weevil': 'pulp weevil', 'stone weevil': 'stone weevil', 'nut weevil': 'nut weevil',
            'fruit fly': 'fruit fly', 'maggot': 'maggot',

            # ===== INPUTS / ACTIONS =====
            'dawa': 'pesticide medicine', 'dawai': 'pesticide medicine', 'dawaai': 'pesticide medicine', 
            'dava': 'pesticide medicine', 'medicine': 'pesticide medicine', 'pesticide': 'pesticide medicine',
            'insecticide': 'insecticide', 'fungicide': 'fungicide', 'herbicide': 'herbicide',
            'chhidkaw': 'spray application', 'chhidkao': 'spray application', 'spray': 'spray application',
            'spray karna': 'spray application', 'chidkao': 'spray application',
            'khad': 'fertilizer manure', 'khat': 'fertilizer manure', 'khaad': 'fertilizer manure',
            'fertilizer': 'fertilizer', 'manure': 'fertilizer manure', 'urea': 'urea', 'dap': 'dap',
            'paani': 'water irrigation', 'pani': 'water irrigation', 'water': 'water irrigation',
            'sinchai': 'irrigation', 'sichai': 'irrigation', 'irrigation': 'irrigation',
            'nuksan': 'damage loss', 'nuksaan': 'damage loss', 'damage': 'damage loss', 'loss': 'damage loss',
            'upchar': 'treatment cure', 'upchaar': 'treatment cure', 'treatment': 'treatment cure', 'cure': 'treatment cure',
            'samadhan': 'solution control', 'solution': 'solution control', 'control': 'solution control',
            'bhav': 'mandi market price rate', 'daam': 'price rate', 'rate': 'price rate', 'price': 'price rate',
            'bhav ka': 'mandi market price rate', 'bhav batao': 'mandi market price rate',
            'subsidy': 'subsidy scheme', 'sabsidi': 'subsidy scheme', 'subsidi': 'subsidy scheme',
            'yojana': 'scheme policy', 'yojna': 'scheme policy', 'scheme': 'scheme policy', 'policy': 'scheme policy',
            'bima': 'insurance claim pmfby', 'beema': 'insurance claim pmfby', 'insurance': 'insurance claim pmfby',
            'pmfby': 'insurance claim pmfby', 'crop insurance': 'insurance claim pmfby',
            'kcc': 'kisan credit card', 'kisan credit card': 'kisan credit card',
            'loan': 'loan', 'karz': 'loan', 'karj': 'loan',
            'beej': 'seed', 'seeds': 'seed', 'seed': 'seed', 'variety': 'variety', 'kismat': 'variety',
            'fasal': 'crop', 'fasal me': 'crop', 'crop': 'crop', 'khet': 'field', 'field': 'field',
            'ped': 'tree', 'ped pe': 'tree', 'tree': 'tree', 'plant': 'plant', 'plants': 'plants',
            'laga hai': 'infested', 'lag gaye': 'infested', 'lag gaya': 'infested', 'infested': 'infested',
            'ke': '', 'me': '', 'mein': '', 'ko': '', 'ka': '', 'ki': '', 'ke': '', 'ka': '',
            'attack': 'attack', 'attack hua': 'attack', 'infected': 'infected',
            'kaise control': 'how to control', 'control kaise': 'how to control', 'rokna': 'control',
            'bachao': 'protect', 'bachaav': 'protect', 'prevention': 'prevention', 'prevent': 'prevention',
            'dose': 'dose', 'quantity': 'dose', 'kitna': 'how much', 'kya dose': 'what dose',
        }

        if custom_dict:
            self.roman_map.update(custom_dict)

        # Roman Hinglish regex with word boundaries
        self.roman_patterns = [
            (re.compile(r'\b' + re.escape(k) + r'\b', re.IGNORECASE), v)
            for k, v in sorted(self.roman_map.items(), key=lambda x: len(x[0]), reverse=True)
        ]

    def expand(self, query: str) -> str:
        """Translates Hinglish input terms into standard BM25 index terms."""
        if not query:
            return ''
        text = query.lower()
        # Apply Roman Hinglish translation
        for pattern, replacement in self.roman_patterns:
            text = pattern.sub(replacement, text)
        # Clean multiple spaces
        text = re.sub(r'\s+', ' ', text).strip()
        return text


if __name__ == "__main__":
    expander = RegionalSynonymExpander()
    
    test_queries = [
        "ganne ke khet me pest insect laga hai",
        "ganne ke khet me kida laga hai", 
        "mango ke ped me pest insect laga hai",
        "aam ke ped me keeda laga hai",
        "gehu me keeda lag gaya",
        "dhan me bimari hai",
        "tamatar me whitefly attack",
        "kela me sigatoka bimari",
    ]
    
    print("Testing RegionalSynonymExpander (Hinglish only):")
    for q in test_queries:
        processed = expander.expand(q)
        print(f"  '{q}' -> '{processed}'")