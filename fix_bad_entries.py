import pandas as pd

df = pd.read_csv('datasetsQueries/Question-Answer/questionsv4kaggle.csv', encoding='utf-8')

# Find the exact bad entries
bad1 = df[df['questions'].str.contains('the sugarcane insect pest', case=False, na=False)]
bad2 = df[df['questions'].str.contains('insects pest in sugarcane', case=False, na=False)]

print('Bad entry 1:')
for idx, row in bad1.iterrows():
    print(f'Row {idx}: Q={repr(row["questions"])} A={repr(row["answers"][:80])}')

print()
print('Bad entry 2:')
for idx, row in bad2.iterrows():
    print(f'Row {idx}: Q={repr(row["questions"])} A={repr(row["answers"][:80])}')

# Fix them
new_answer = '''For sugarcane insect/pest infestation, use specific pesticides based on pest type:

1. **Early Shoot Borer / Top Borer / Stalk Borer**:
   - Chlorpyrifos 20 EC (Tricel/Classic) @ 2 ml/litre water - soil drenching at base
   - Fipronil 5 SC (Regent/Stalker) @ 1-2 ml/litre water
   - Monocrotophos 36 SL (Tatamono/Nuvacron) @ 2 ml/litre water
   - Carbofuran 3G (Furadon) @ 10-15 gm/plant in ring method

2. **Internode Borer / Stem Borer**:
   - Chlorpyrifos 20 EC @ 2 ml/litre water
   - Flubendiamide 39.35% SC @ 0.2 ml/litre water
   - Rynaxypyr 18.5% SC (Coragen) @ 0.3 ml/litre water
   - Cartap hydrochloride 50% SP @ 1 g/litre water

3. **Aphids / Whitefly / Woolly Aphid / Scale Insects**:
   - Imidacloprid 17.8% SL @ 0.3-0.5 ml/litre water
   - Thiamethoxam 25% WG @ 0.3 g/litre water
   - Malathion 50 EC @ 2 ml/litre water
   - Dinotefuran 20% SG @ 0.3 g/litre water

4. **Termites / White Grubs / Root Borer**:
   - Fipronil 5 SC @ 1-2 ml/litre water (soil drenching)
   - Chlorpyrifos 20 EC @ 2-3 ml/litre water (soil drenching)
   - Malathion 5% Dust @ 3-5 kg/bigha
   - Phorate 10G (Umet) @ 2-3 kg/bigha

5. **Leaf Eating Caterpillar / Leaf Miner / Gundi Bug**:
   - Chlorpyrifos 20 EC @ 2 ml/litre water
   - Quinalphos 25 EC @ 2 ml/litre water
   - Profenofos 50 EC @ 2 ml/litre water
   - Triazophos 40 EC (Tarzan) @ 2 ml/litre water

6. **Red Rot / Wilt / Fungal Diseases**:
   - Carbendazim (Bavistin) 50% WP @ 1-2 gm/litre water
   - Mancozeb (Indofil M-45/Dithane M-45) @ 2-3 gm/litre water
   - Hexaconazole (Rosan Plus/Contaf) @ 1-2 ml/litre water
   - Propiconazole (Tilt/Saaf) @ 1-2 ml/litre water

**Cultural/Mechanical**:
- Sett treatment: Carbendazim 1 gm + Malathion 200 ml + Urea 1 kg per 100L water (15 min dip)
- Trash mulching, light traps (1/ha), pheromone traps (10/ha)
- Remove & destroy infested shoots, clean cultivation

**Application**: Spray at 10-15 days interval, 2-3 sprays. Evening preferred.
**Waiting Period**: 21 days Chlorpyrifos/Monocrotophos, 14 days neonicotinoids.
**Safety**: PPE, avoid bee activity, follow label instructions.'''

# Fix entry 1
mask1 = df['questions'].str.contains('the sugarcane insect pest', case=False, na=False)
if mask1.any():
    df.loc[mask1, 'answers'] = new_answer
    print(f'Fixed {mask1.sum()} rows for "the sugarcane insect pest"')

# Fix entry 2
mask2 = df['questions'].str.contains('insects pest in sugarcane', case=False, na=False)
if mask2.any():
    df.loc[mask2, 'answers'] = new_answer
    print(f'Fixed {mask2.sum()} rows for "insects pest in sugarcane"')

df.to_csv('datasetsQueries/Question-Answer/questionsv4kaggle.csv', index=False, encoding='utf-8')
print('Saved.')