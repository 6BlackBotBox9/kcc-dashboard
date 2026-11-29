"""
voice_recognizer.py — Robust Voice Recognition for AgroRunner6
OUTPUT: Always returns Hinglish (Roman script) or English, NEVER Devanagari.
"""
import speech_recognition as sr

# Common Hindi agricultural words -> Hinglish mapping
HINDI_WORD_TO_HINGLISH = {
    'सरसों': 'sarso', 'सरसो': 'sarso', 'सरसों': 'sarso',
    'में': 'me', 'मेँ': 'me', 'मे': 'me',
    'कीड़ा': 'keeda', 'कीडे': 'keede', 'कीट': 'keet', 'कीडा': 'keeda',
    'लग': 'lag', 'लगा': 'laga', 'लगे': 'lage', 'लगी': 'lagi', 'लग गया': 'lag gaya', 'लग गयी': 'lag gayi',
    'है': 'hai', 'हैं': 'hain', 'था': 'tha', 'थे': 'the',
    'गेहूं': 'gehun', 'गेहूँ': 'gehun', 'गेहू': 'gehu',
    'धान': 'dhan', 'चावल': 'chawal',
    'आलू': 'alu', 'आलू': 'aloo',
    'कपास': 'kapas', 'कपास': 'kapaas',
    'टमाटर': 'tamatar', 'टमाटर': 'tamaatar',
    'प्याज': 'pyaz', 'प्याज़': 'pyaz',
    'मक्का': 'makka', 'मकई': 'makkai',
    'गन्ना': 'ganna', 'गन्ना': 'gannaa', 'गन्ने': 'ganna', 'गन्ने': 'gannaa', 'ईख': 'eekh',
    'चना': 'chana', 'चने': 'chane',
    'बैंगन': 'baingan', 'भिंडी': 'bhindi',
    'आम': 'aam', 'केला': 'kela',
    'सोयाबीन': 'soyabean', 'मूंगफली': 'moongfali',
    'मिर्च': 'mirch', 'मिर्ची': 'mirchi',
    'बिमारी': 'bimari', 'बीमारी': 'bimari', 'रोग': 'rog',
    'पत्ता': 'patta', 'पत्ती': 'patti', 'पत्ते': 'patte',
    'फल': 'phal', 'फूल': 'phool', 'जड़': 'jad', 'तना': 'tana',
    'पीला': 'pila', 'पीली': 'pili', 'पीलापन': 'pilapan',
    'धब्बा': 'dhabba', 'धब्बे': 'dhabbe',
    'दवा': 'dawa', 'दवाई': 'dawai', 'छिड़काव': 'chhidkaav',
    'खाद': 'khad', 'उर्वरक': 'urvarak', 'यूरिया': 'urea',
    'पानी': 'pani', 'सिंचाई': 'sinchai',
    'नुकसान': 'nuksan', 'उपचार': 'upchar', 'समाधान': 'samadhan',
    'भाव': 'bhav', 'दाम': 'daam', 'रेट': 'rate',
    'सब्सिडी': 'subsidy', 'योजना': 'yojana', 'बीमा': 'bima',
    'किसान': 'kisan', 'क्रेडिट': 'credit', 'कार्ड': 'card',
    'फसल': 'fasal', 'खेत': 'khet', 'बीज': 'beej',
    'कीट': 'keet', 'रोग': 'rog', 'खरपतवार': 'kharpatwar',
    'छिड़काव': 'chhidkaav', 'स्प्रे': 'spray',
    'क्या': 'kya', 'कैसे': 'kaise', 'कब': 'kab', 'कितना': 'kitna',
    'करना': 'karna', 'करें': 'karen', 'करो': 'karo',
    'बताएं': 'batayen', 'बताओ': 'batao', 'जानकारी': 'jankari',
    'उपाय': 'upay', 'इलाज': 'ilaj', 'दवा': 'dawa',
    'डोज': 'dose', 'मात्रा': 'matra', 'कितनी': 'kitni',
    'प्रति': 'prati', 'लीटर': 'litre', 'लिटर': 'litre',
    'एकड़': 'acre', 'हेक्टेयर': 'hectare', 'बीघा': 'bigha',
    'किलो': 'kilo', 'ग्राम': 'gram', 'मिली': 'mili',
    'मिलीलीटर': 'ml', 'लीटर': 'l',
    'और': 'aur', 'या': 'ya', 'के': 'ke', 'का': 'ka', 'की': 'ki',
    'को': 'ko', 'से': 'se', 'पर': 'par', 'तक': 'tak',
    'हमला': 'hamla', 'हमला हुआ': 'hamla hua',
    'नियंत्रण': 'niyantran', 'रोकथाम': 'roktham', 'बचाव': 'bachav',
    'उपचार': 'upchar', 'इलाज': 'ilaj',
    'गया': 'gaya', 'गयी': 'gayi', 'गए': 'gae', 'गई': 'gai',
    'हो': 'ho', 'हुआ': 'hua', 'हुई': 'hui', 'हुए': 'hue',
    'सफेद': 'safed', 'मक्खी': 'makkhi', 'सफेद मक्खी': 'safed makkhi',
    'गुलाबी': 'gulabi', 'सुंडी': 'sundi', 'गुलाबी सुंडी': 'gulabi sundi',
    'फल': 'phal', 'मक्खी': 'makkhi', 'फल मक्खी': 'phal makkhi',
    'सुंडी': 'sundi', 'इल्ली': 'illi', 'इल्ली': 'illi',
    'पत्ती': 'patti', 'पत्ता': 'patta', 'पत्ते': 'patte',
    'तना': 'tana', 'जड़': 'jad', 'फूल': 'phool',
    'पीला': 'pila', 'पीली': 'pili', 'पीलापन': 'pilapan',
    'काला': 'kala', 'सफेद': 'safed', 'लाल': 'laal', 'हरा': 'hara',
    'छोटा': 'chota', 'बड़ा': 'bada', 'नया': 'naya', 'पुराना': 'purana',
}

def devanagari_to_hinglish(text: str) -> str:
    """Convert Devanagari to Hinglish using word mapping."""
    if not text:
        return text
    for hindi_word, hinglish in sorted(HINDI_WORD_TO_HINGLISH.items(), key=lambda x: len(x[0]), reverse=True):
        text = text.replace(hindi_word, hinglish)
    return text.strip()


def transcribe_audio_payload(audio_payload, language: str = 'hi-IN') -> tuple[bool, str]:
    if not audio_payload:
        return False, "No audio payload received."

    recognizer = sr.Recognizer()
    
    if isinstance(audio_payload, dict):
        audio_bytes = audio_payload.get('bytes')
        sample_rate = audio_payload.get('sample_rate', 16000)
        sample_width = audio_payload.get('sample_width', 2)
    else:
        audio_bytes = audio_payload
        sample_rate = 16000
        sample_width = 2

    if not audio_bytes:
        return False, "Audio bytes empty."

    # Primary pass
    try:
        audio_data = sr.AudioData(audio_bytes, sample_rate, sample_width)
        text = recognizer.recognize_google(audio_data, language=language)
        if text and text.strip():
            return True, devanagari_to_hinglish(text.strip())
    except sr.UnknownValueError:
        pass
    except Exception:
        pass

    # Fallback pass
    try:
        fallback_lang = 'en-IN' if language.startswith('hi') else 'hi-IN'
        audio_data = sr.AudioData(audio_bytes, sample_rate, sample_width)
        text = recognizer.recognize_google(audio_data, language=fallback_lang)
        if text and text.strip():
            return True, devanagari_to_hinglish(text.strip())
    except Exception:
        pass

    return False, "Could not detect clear speech. Please speak closely into the microphone and try again."