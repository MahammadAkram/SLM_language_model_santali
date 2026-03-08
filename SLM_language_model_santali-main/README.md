# Vysishtya Karanam - 2022102044
# Language Models and Agents - Mini Project

**Language-1:** English

**Language-2:** Telugu

**Language-3:** Santali


## Model Access

Links to all pretrained and fine-tuned models can be found [here](https://1drv.ms/f/c/fce24d34abcf7000/Et4yaQVvgQFEmFgEh1ZjF9gBDr0MPXPxq5XrcVc03UzLiw?e=xzhQcH).


## Phase 1: Data Collection and Preprocessing

### English Data Sources
- https://huggingface.co/datasets/wikimedia/wikipedia/viewer/20231101.en (~3B words)
### Telugu Data Sources
- https://huggingface.co/datasets/ai4bharat/sangraha/viewer/verified/tel (~2B words)
### Santali Data Sources
- https://github.com/SAURABHMISHRA55/Internship-LTRC-IIIT-Hyderabad/tree/main
- https://huggingface.co/datasets/ai4bharat/IndicCorpV2/blob/main/data/sat.txt
- https://huggingface.co/datasets/ai4bharat/sangraha/viewer/verified/sat?views%5B%5D=verified_sat
- https://huggingface.co/datasets/ai4bharat/Indic-Rag-Suite/viewer/sat
- https://huggingface.co/datasets/cfilt/IITB-IndicMonoDoc/tree/main/sat
- https://huggingface.co/datasets/google/smol/viewer/smolsent__en_sat?views%5B%5D=smolsent__en_sat&row=2
- https://huggingface.co/datasets/wikimedia/wikipedia
- https://huggingface.co/datasets/sarvamai/tatoeba-indic/viewer/sat?views%5B%5D=sat
- https://huggingface.co/datasets/wikimedia/wikipedia/viewer/20231101.sat
- https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/viewer/sat_Olck?views%5B%5D=sat_olck_train
- https://huggingface.co/datasets/HPLT/HPLT2.0_cleaned
- https://huggingface.co/datasets/openlanguagedata/flores_plus


Doc with number of words in each dataset for Santali: [Link](https://iiithydstudents-my.sharepoint.com/:x:/g/personal/vysishtya_karanam_students_iiit_ac_in/ESbs3z7YrbpNsv4Z182rEuQBeZEu-vBai0rlxJaWfdRMfg?e=c3GnmR)

(~80M words in Konkani)

## Phase 2: Tokenizer Training

For the tokenizer, since we are in a multilingual setting, we have used "Parity Aware BP" for training tokenizer.

- [Paper](https://www.arxiv.org/pdf/2508.04796)
- [Code](https://github.com/swiss-ai/parity-aware-bpe/tree/main)

## Phase 3: Model Pretraining

A Small Language Model was trained from scratch on the 3B+ token multilingual corpus.

* **Model Architecture:** Gemma3
* **Parameters:** ~150 Million
* **Objective:** Causal Language Modeling (next-token prediction)

## Phase 4: Fine-tuning

The pretrained model underwent a two-stage fine-tuning process to enhance its capabilities.

1. **Task-Specific Fine-tuning:** The model was trained on specialized creative and structured-data tasks.
   * **FT21:** Table Extraction
   * **FT76:** Story Continuation

2. **Instruction & Q&A Alignment:** The model was further trained on a multilingual question-answering dataset to improve its ability to follow instructions and act as a helpful assistant.


The tree structure of the folder is 

```bash
    vysishtya@vyshu:~/4_1_files/lma/mini-project-slm-vyshh09$ tree
.
├── Dataset
│   ├── cleaned_santali.txt
│   ├── dev_eng.txt
│   ├── dev.sat_Olck
│   ├── dev_sat.txt
│   ├── dev_tel.txt
│   ├── ft_data
│   │   ├── final_train.json
│   │   ├── test_story_continuation.json
│   │   ├── test_tables.json
│   │   ├── train_story_continuation.json
│   │   └── train_tables.json
│   └── README.md
├── docs
│   ├── 2022102044_miniproject.pdf
│   ├── 2022102044_Vysishtya_mid.pdf
│   └── LMA_Mini_Project_1.pdf
├── outputs
│   ├── finetuned_results
│   │   ├── stories_results.txt
│   │   └── tables_text_results.txt
│   ├── pretrained_results
│   │   └── pretrained.txt
│   ├── pretrain_logs
│   │   └── wb_output.log
│   └── qna_finetuned
│       ├── stories_qna.txt
│       └── tables_qna.txt
├── plots
│   └── wandb_loss.png
├── README.md
├── src
│   ├── data_preprocessing
│   │   ├── ft_data
│   │   │   ├── datagen.py
│   │   │   ├── merge.py
│   │   │   ├── sat_stories_gen.py
│   │   │   ├── sat_tables_gem.py
│   │   │   ├── stories_ft.py
│   │   │   ├── story_final.py
│   │   │   ├── tel_gem.py
│   │   │   └── telugu_stories.py
│   │   ├── get_dev_data.py
│   │   ├── get_english_data.py
│   │   ├── get_santali_data.py
│   │   ├── get_telugu_data.py
│   │   ├── preprocess.py
│   │   ├── sampling.py
│   │   └── unicode_normalization.py
│   ├── model
│   │   ├── ft_eval.py
│   │   ├── gemma3_ft.py
│   │   ├── gemma3_pretrain.py
│   │   ├── perplexity_cal.py
│   │   ├── qna_ft_eval.py
│   │   └── qna_ft.py
│   ├── parity_aware_bpe
│   │   ├── HF_tokenizer.py
│   │   ├── __init__.py
│   │   ├── learn_bpe.py
│   │   ├── parity_aware_learn_bpe.py
│   │   ├── stories_results.txt
│   │   └── tokenizer_coverage.py
│   ├── sat_tok_en.txt
│   ├── sat_tok_sat.txt
│   ├── sat_tok_tel.txt
│   ├── stats.md
│   └── translation
│       ├── IndicTrans-2_RoPE.py
│       └── ssmt.py
└── tokenizer
    ├── merges.txt
    ├── special_tokens_map.json
    ├── tokenizer_config.json
    ├── tokenizer.json
    └── vocab.json

16 directories, 60 files

```