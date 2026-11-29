from voice_recognizer import devanagari_to_hinglish

test_cases = [
    'सरसों में कीड़ा लग गया है',
    'सरसों में कीड़ा है',
    'गेहूं में कीट लगा है',
    'धान में बिमारी है',
    'टमाटर में सफेद मक्खी',
    'आम में फल मक्खी',
    'कपास में गुलाबी सुंडी',
]

print('Testing Devanagari to Hinglish conversion:')
for t in test_cases:
    result = devanagari_to_hinglish(t)
    with open('test_output.txt', 'a', encoding='utf-8') as f:
        f.write(f'Input: {t}\n')
        f.write(f'Output: {result}\n\n')

print('Done. Check test_output.txt')