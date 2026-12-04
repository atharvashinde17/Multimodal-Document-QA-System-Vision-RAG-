# Evaluation results

Document: `samples/physics_notes.pdf` (6 pages). Models: `qwen2.5vl:3b` (vision), `nomic-embed-text` (embeddings). Indexing took 23.3 s.

| Metric | Result |
|---|---|
| Routing accuracy | 15/16 (94%) |
| Retrieval hit@1 | 15/15 (100%) |
| Retrieval hit@3 | 15/15 (100%) |
| Correct answers (in-scope questions) | 15/16 (94%) |
| Correct refusals (out-of-scope questions) | 4/4 (100%) |
| False refusals (in-scope questions refused) | 1 |
| Mean time per question | 2.1 s |

## Per question

| | Question | Route | Pages retrieved | Answer |
|---|---|---|---|---|
| ✅ | What is the density of copper? | FACTUAL | 2, 6, 4 | The density of copper is 8960 kg/m³. |
| ❌ | What is the density of gold? | FACTUAL | 2, 6, 3 | The answer isn't available in the document. |
| ✅ | Which month had the highest rainfall in the chart? | FACTUAL | 3, 2, 6 | July |
| ✅ | How much rain fell in August? | FACTUAL | 3, 2, 6 | 520 mm |
| ✅ | What is the formula for resistors in series? | MATH | 4, 2, 1 | R = R1 + R2 + R3 + ... |
| ✅ | What does the symbol u stand for in the equations of motion? | FACTUAL | 1, 2, 6 | The symbol u stands for the initial velocity (m/s). |
| ✅ | What is the specific heat capacity of water? | FACTUAL | 6, 2, 4 | The specific heat capacity of water is 4186 J/(kg K). |
| ✅ | What is the specific heat capacity of copper? | FACTUAL | 6, 2, 4 | 385 J/(kg K) |
| ✅ | Where is the fire extinguisher in the laboratory? | FACTUAL | 5, 2, 6 | The fire extinguisher is next to the main door. |
| ✅ | Are students allowed to pipette by mouth? | FACTUAL | 5, 1, 2 | No, students are not allowed to pipette by mouth. |
| ✅ | A car starts from rest and accelerates at 2 m/s^2 for 5 s. How far does it travel? | MATH | 1, 2, 4 | 25.00 m |
| ✅ | What current flows when a 9 V battery is connected across a 3 ohm resistor? | MATH | 4, 2, 5 | The current is 3.00 A. |
| ✅ | How much heat is needed to raise the temperature of 2 kg of water by 10 K? | MATH | 6, 2, 3 | 83720 J |
| ✅ | What is the mass of 0.5 cubic metres of aluminium? | MATH | 2, 6, 1 | The mass of 0.5 cubic metres of aluminium is 1350.00 kg. |
| ✅ | What is the total resistance of a 6 ohm and a 3 ohm resistor connected in parallel? | MATH | 4, 2, 6 | The total resistance of the resistors in parallel is 2.0 ohms. |
| ✅ | Give me a summary of this document. | SUMMARY | 1, 2, 5 | The document contains various pages of information, including:  1. Kinematics: equations of motion for motion in a straight line with consta… |
| ✅ | Who won the 2018 FIFA World Cup? | FACTUAL | 2, 3, 6 | The answer isn't available in the document. |
| ✅ | Write a formal letter to the principal asking for two days of leave. | FACTUAL | 5, 2, 6 | The answer isn't available in the document. |
| ✅ | What is the capital of Australia? | FACTUAL | 1, 3, 2 | The answer isn't available in the document. |
| ✅ | Explain how photosynthesis works in plants. | FACTUAL | 6, 4, 2 | The answer isn't available in the document. |
