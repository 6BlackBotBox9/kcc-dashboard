from voice_recognizer import devanagari_to_hinglish

test_cases = [
    'गन्ने में कीड़ा लगा है',
    'गन्ने में कीट है',
    'गन्ने के खेत में कीड़ा',
    'गन्ना में कीड़ा',
]

for t in test_cases:
    result = devanagari_to_hinglish(t)
    with open('test_ganne_output.txt', 'a', encoding='utf-8') as f:
        f.write('Input: ' + t + '\n')
        f.write('Output: ' + result + '\n\n')

with open('test_ganne_output.txt', 'a', encoding='utf-8') as f:
    f.write('Done.\n')