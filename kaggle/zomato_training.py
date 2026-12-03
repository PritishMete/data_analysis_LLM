"""Fine-tune the Zomato Bangalore query-planning adapter on Kaggle."""
import csv, json, random, re, subprocess, sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "accelerate", "bitsandbytes>=0.46.1"], check=True)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

FIELDS = ["name", "online_order", "book_table", "rate", "votes", "location", "rest_type", "cuisines", "approx_cost(for two people)"]
dataset_files = list(Path("/kaggle/input").glob("**/zomato.csv"))
assert dataset_files, "Attach the Zomato Bangalore Course Data input first"
with dataset_files[0].open(encoding="utf-8", errors="replace", newline="") as stream:
    dataset_columns = next(csv.reader(stream))
assert set(FIELDS).issubset(dataset_columns), "The attached CSV does not match the Zomato course schema"
print("DATASET", dataset_files[0], "COLUMNS", len(dataset_columns), flush=True)

FAMILIES = [
    (
        ["Which Bangalore location has the most restaurants?", "Bangalore ke kis location mein sabse zyada restaurants hain?", "Find the area with the highest restaurant count", "Restaurant count location wise dikhao"],
        {"operation":"aggregate","group_by":"location","column":"name","function":"count","order":"desc","limit":1},
    ),
    (
        ["Which cuisine is offered by the most restaurants?", "Kis cuisine ko sabse zyada restaurants offer karte hain?", "Most common cuisine batao", "Rank cuisines by restaurant count"],
        {"operation":"explode_aggregate","explode":"cuisines","group_by":"cuisines","column":"name","function":"count","order":"desc","limit":10},
    ),
    (
        ["How does online ordering affect restaurant rating?", "Online ordering available hone se rating par kya effect padta hai?", "Compare average rating with and without online orders", "Online order aur rating ka relation dikhao"],
        {"operation":"aggregate","group_by":"online_order","column":"rate","function":"mean"},
    ),
    (
        ["Do table booking restaurants have a higher average rating?", "Table booking wale restaurants ki average rating zyada hoti hai kya?", "Compare ratings by table booking availability", "Average rate for book table yes versus no"],
        {"operation":"aggregate","group_by":"book_table","column":"rate","function":"mean"},
    ),
    (
        ["Which price range has the best restaurant ratings?", "Kis price range mein ratings sabse achhi hain?", "Compare average rating across cost bands", "Best rated budget segment batao"],
        {"operation":"bin_aggregate","bin_column":"approx_cost(for two people)","bins":[0,500,1000,1500,2500,100000],"column":"rate","function":"mean","order":"desc"},
    ),
    (
        ["Which restaurants are most popular based on votes?", "Votes ke basis par sabse popular restaurants kaun se hain?", "Show top voted restaurants", "Highest votes wale restaurants dikhao"],
        {"operation":"rank","column":"votes","direction":"desc","limit":10,"select":["name","location","votes","rate"]},
    ),
    (
        ["Which restaurant type has the highest average rating?", "Casual Dining Buffet Cafe mein kis type ki average rating sabse zyada hai?", "Rank restaurant types by mean rating", "Best rated rest type batao"],
        {"operation":"aggregate","group_by":"rest_type","column":"rate","function":"mean","order":"desc","limit":10},
    ),
    (
        ["How can we recommend the best restaurant to a customer?", "Customers ke liye best restaurant recommendation kaise banaye?", "Recommend restaurants using rating votes cost cuisine and location", "Build a customer restaurant recommendation ranking"],
        {"operation":"recommend","features":["location","cuisines","rate","votes","approx_cost(for two people)","online_order","book_table"],"score":"weighted_normalized","limit":10},
    ),
]

PREFIXES = ["", "Please ", "Can you ", "Mujhe ", "I want to know: "]
SUFFIXES = ["", " in Bangalore", " please", " from this Zomato data", " jaldi batao"]

def variants(seed, index):
    rng = random.Random(1000 + index)
    rows = []
    for _ in range(45):
        q = rng.choice(PREFIXES) + rng.choice(seed)
        if rng.random() < 0.55:
            q += rng.choice(SUFFIXES)
        q = re.sub(r"\s+", " ", q).strip()
        rows.append(q)
    return sorted(set(rows))

train, test = [], []
for i, (questions, plan) in enumerate(FAMILIES):
    generated = variants(questions, i)
    held_out = [
        f"Analyze Zomato question family {i+1}: {questions[-1]}",
        f"Could you answer this differently: {questions[1]}",
    ]
    train.extend((q, plan) for q in generated if q not in held_out)
    test.extend((q, plan) for q in held_out)

assert not ({q.casefold() for q, _ in train} & {q.casefold() for q, _ in test})
random.Random(42).shuffle(train)

def prompt(q):
    return "Zomato Bangalore analytics question to JSON plan. Allowed columns=" + json.dumps(FIELDS) + "\nQuestion=" + q + "\nPlan="

assert torch.cuda.is_available(), "Enable a Kaggle GPU accelerator first"
name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(name)
base = AutoModelForCausalLM.from_pretrained(
    name,
    device_map={"": 0},
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16),
)
model = get_peft_model(
    prepare_model_for_kbit_training(base),
    LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj","k_proj","v_proj","o_proj"]),
)
optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)

for epoch in range(4):
    model.train()
    total = 0.0
    for q, plan in train:
        left = tokenizer.encode(prompt(q))
        right = tokenizer.encode(json.dumps(plan, separators=(",", ":")), add_special_tokens=False) + [tokenizer.eos_token_id]
        ids = torch.tensor([left + right], device="cuda")
        labels = torch.tensor([[-100] * len(left) + right], device="cuda")
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); optimizer.zero_grad()
        total += float(loss)
    print(f"epoch {epoch+1} loss {total/len(train):.4f}", flush=True)

out = Path("/kaggle/working/zomato_candidate_v1")
out.mkdir(parents=True, exist_ok=True)
model.save_pretrained(out)
tokenizer.save_pretrained(out)
(out / "training_corpus.json").write_text(json.dumps([{"question":q,"plan":p} for q,p in train], indent=2))

model.eval(); results = []
for q, expected in test:
    inputs = tokenizer(prompt(q), return_tensors="pt").to("cuda")
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=180, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    raw = tokenizer.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    try: prediction = json.loads(raw)
    except ValueError: prediction = None
    results.append({"question":q,"expected":expected,"prediction":prediction,"correct":prediction==expected,"raw":raw})

score = sum(x["correct"] for x in results)
(out / "evaluation.json").write_text(json.dumps(results, indent=2))
(out / "manifest.json").write_text(json.dumps({"domain":"zomato","base_model":name,"score":score,"total":len(results),"families":8}, indent=2))
subprocess.run(["zip", "-qr", "/kaggle/working/zomato_candidate_v1_bundle.zip", str(out)], check=True)
print(f"ZOMATO_V1_RESULT {score} / {len(results)}", flush=True)
print("BUNDLE /kaggle/working/zomato_candidate_v1_bundle.zip", flush=True)
