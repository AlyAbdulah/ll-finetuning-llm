# Fine-Tuning for LLMs: From Beginner to Advanced

Exercises from the LinkedIn Learning course [**Fine-Tuning for LLMs: From Beginner to Advanced**](https://www.linkedin.com/learning/fine-tuning-for-llms-from-beginner-to-advanced), updated to work with current package versions and shared here in case it saves someone else the debugging time.

The original course was written against an older stack (TensorFlow 2.15, Keras 2.15, Transformers 4.35). All notebooks have been migrated to the modern PyTorch + Hugging Face ecosystem that you'll actually encounter in the wild today.

---

## What Changed

The course material used TensorFlow-based APIs that have since been deprecated or removed. Every notebook has been updated with the following changes:

- `TFAutoModelForSeq2SeqLM` / `TFAutoModelForSequenceClassification` → `AutoModelForSeq2SeqLM` / `AutoModelForSequenceClassification`
- `return_tensors="tf"` → `return_tensors="pt"`
- `tokenizer.as_target_tokenizer()` context manager → direct tokenizer call
- `.to_tf_dataset()` + Keras `compile/fit` → Hugging Face `Trainer` API
- `model.get_layer(...).trainable = False` → `param.requires_grad = False`
- Custom `LoRALayer` class → `peft` library (`get_peft_model`, `LoraConfig`)
- `tokenizer=` in `Trainer` → `processing_class=` (renamed in recent transformers)
- `evaluation_strategy` → `eval_strategy` (renamed in recent transformers)
- `nltk.download('punkt')` → `nltk.download('punkt_tab')` (renamed in NLTK 3.9)
- TF softmax in sentiment → `torch.nn.functional.softmax`
- DataLoader collation fixes for variable-length sequences (`DataCollatorForSeq2Seq` + `remove_columns`)
- Device handling throughout — `.to(device)` on inputs and models for GPU compatibility

---

## Course Structure

### Chapter 2 — Prompt Engineering & Few-Shot Learning
| Notebook | Topic |
|---|---|
| `02-04-prompt-engineering.ipynb` | Prompt engineering basics with Flan-T5 |
| `02-05-icl-fewshots.ipynb` | In-context learning and few-shot examples |
| `02-07-article-translations-few-shot-learning.ipynb` | Few-shot translation |

### Chapter 3 — Transfer Learning
| Notebook | Topic |
|---|---|
| `03-03-transfer-learning.ipynb` | Transfer learning with layer freezing |
| `03-05-transfer-learning-evaluation.ipynb` | ROUGE & BLEU evaluation |
| `03-06-translation.ipynb` | English → German translation fine-tuning |

### Chapter 4 — LoRA & PEFT
| Notebook | Topic |
|---|---|
| `04-04-peft-lora-adapters.ipynb` | LoRA fine-tuning with Flan-T5 |
| `04-06-peft-lora-experiments.ipynb` | Comparing LoRA ranks and batch sizes |
| `04-07-lora-fine-tuning.ipynb` | LoRA fine-tuning exercise |

### Chapter 5 — Applied Fine-Tuning
| Notebook | Topic |
|---|---|
| `05-01-sentiment-analysis.ipynb` | DistilBERT sentiment classification (SST-2) |
| `05-02-qna-model-squad-v2-dataset.ipynb` | Question answering on SQuAD v2 |
| `05-03-lora-finetuning-summerization.ipynb` | LoRA summarization on CNN/DailyMail |
| `05-04-chatbot.ipynb` | Flask chatbot combining all three models |

---

## Environment

All notebooks are designed to run on **Google Colab with a free T4 GPU**. No local GPU or paid VM needed.

```
Python        3.10+
transformers  latest
datasets      latest
peft          latest
accelerate    latest
evaluate      latest
torch         latest (CUDA)
flask         latest      # Chapter 5 only
rouge-score   latest      # Chapter 5 only
nltk          latest      # Chapter 5 only
```

Install everything needed per chapter with the `!pip install` cell at the top of each notebook.

---

## Key Concepts Covered

- **Prompt engineering** — zero-shot and few-shot prompting with instruction-tuned models
- **Transfer learning** — freezing pretrained layers and fine-tuning only the output head
- **LoRA (Low-Rank Adaptation)** — parameter-efficient fine-tuning with the PEFT library
- **Evaluation** — ROUGE and BLEU scoring for generation tasks, accuracy for classification
- **Deployment** — serving multiple models behind a Flask API with sentiment-aware routing

---

## Notes

The chatbot in Chapter 5 uses `gpt2-large` as the fallback response model. GPT-2 is a text completion model, not a conversational one, so its responses will read as text continuations rather than chat replies — that's expected behavior in the context of this exercise, not a bug.

LoRA rank experiments in `04-06` can take a while on a free T4. Start with a smaller subset and fewer rank/batch combinations to verify things run before committing to the full experiment.

---

## Course Link

[Fine-Tuning for LLMs: From Beginner to Advanced — LinkedIn Learning](https://www.linkedin.com/learning/fine-tuning-for-llms-from-beginner-to-advanced)