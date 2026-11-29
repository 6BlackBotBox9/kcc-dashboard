import pandas as pd
import re

df = pd.read_csv('datasetsQueries/Question-Answer/questionsv4kaggle.csv', encoding='utf-8')

print('=== BASIC STATS ===')
print('Total rows:', len(df))
print('Null questions:', df['questions'].isna().sum())
print('Null answers:', df['answers'].isna().sum())
print('Empty questions:', (df['questions'].str.strip() == '').sum())
print('Empty answers:', (df['answers'].str.strip() == '').sum())

print()
print('=== ANSWER QUALITY ISSUES ===')
# Very short answers
short = df[df['answers'].str.len() < 20]
print('Answers < 20 chars:', len(short))

# 'explain in details' type
explain = df[df['answers'].str.contains('explain in details?', case=False, na=False)]
print('"explain in details" answers:', len(explain))

# 'given in details' type
given = df[df['answers'].str.contains('given in details?', case=False, na=False)]
print('"given in details" answers:', len(given))

# 'explained in details' type
explained = df[df['answers'].str.contains('explained in details?', case=False, na=False)]
print('"explained in details" answers:', len(explained))

# 'suggested him in details' type
sugg = df[df['answers'].str.contains('suggested.*in details?', case=False, na=False)]
print('"suggested in details" answers:', len(sugg))

# 'advised him in details' type
advised = df[df['answers'].str.contains('advised.*in details?', case=False, na=False)]
print('"advised in details" answers:', len(advised))

# Forwarded/transferred
forward = df[df['answers'].str.contains('forward|transfer|contact.*kvk|contact.*expert', case=False, na=False)]
print('Forwarded/transferred answers:', len(forward))

# Non-English/gibberish
gibberish = df[df['answers'].str.contains(r'[?]{3,}', na=False)]
print('Answers with 3+ question marks:', len(gibberish))

# Very long answers (maybe merged)
long = df[df['answers'].str.len() > 2000]
print('Answers > 2000 chars:', len(long))

# Duplicate questions
dup_q = df[df.duplicated(subset=['questions'], keep=False)]
print('Duplicate questions:', len(dup_q))

# Duplicate answers
dup_a = df[df.duplicated(subset=['answers'], keep=False)]
print('Duplicate answers:', len(dup_a))

print()
print('=== QUESTION PATTERNS ===')
ask = df[df['questions'].str.startswith('asking about', na=False)]
print('Starts with "asking about":', len(ask))

qr = df[df['questions'].str.startswith('query regarding', na=False)]
print('Starts with "query regarding":', len(qr))

asked = df[df['questions'].str.startswith('asked about', na=False)]
print('Starts with "asked about":', len(asked))

wtk = df[df['questions'].str.startswith('want to know', na=False)]
print('Starts with "want to know":', len(wtk))

tell = df[df['questions'].str.startswith('tell', na=False)]
print('Starts with "tell":', len(tell))

# Show samples of problematic answers
print()
print('=== SAMPLE PROBLEMATIC ANSWERS ===')
for idx, row in explain.head(10).iterrows():
    print(f'Q: {row["questions"][:80]}...')
    print(f'A: {row["answers"][:100]}...')
    print()