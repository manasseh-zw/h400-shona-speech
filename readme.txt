HIT400 CAPSTONE PROJECT - SUBMISSION SUPPLEMENTARY MATERIAL
PROJECT TITLE: Shona Speech-to-Speech (S2S) Translation & Orchestration System
CANDIDATE:     [Your Name Here]
REGISTRATION:  [Your Registration Number Here]

================================================================================
HUGGING FACE PUBLICATIONS & HOSTED REPOSITORIES
================================================================================

Due to the substantial file sizes of machine learning model checkpoints and raw 
audio datasets (totaling over 9 GB), the key artifacts curated and trained during 
this capstone project have been published and hosted on the Hugging Face Hub. 

This ensures academic transparency, open-source reproducibility, and high-speed 
API inference for orchestration. Below are the official publication links:

--------------------------------------------------------------------------------
1. CURATED SHONA AUDIO DATASET
--------------------------------------------------------------------------------
* Title:       Shona Speech Dataset (Annotated & Curation)
* Repository:  manassehzw/sna-dataset-annotated
* Link:        https://huggingface.co/datasets/manassehzw/sna-dataset-annotated
* Description: 
  This dataset represents the consolidated, cleaned, and speaker-annotated 
  corpus built for Shona speech recognition and synthesis. It underwent 
  rigorous volume normalization, silent-interval trimming, resemble-enhance 
  bakeoffs, and gender classification mapping as part of the data engineering 
  pipeline.

--------------------------------------------------------------------------------
2. FINE-TUNED SHONA ACOUSTIC MODEL (ASR)
--------------------------------------------------------------------------------
* Title:       Shona Wav2Vec2-BERT 2.0 Acoustic Model
* Repository:  manassehzw/sna-w2v-bert-2.0-asr
* Link:        https://huggingface.co/manassehzw/sna-w2v-bert-2.0-asr
* Description: 
  A state-of-the-art Shona Automatic Speech Recognition (ASR) acoustic model, 
  fine-tuned on the curated Shona speech corpus. It leverages self-supervised 
  representations from Wav2Vec2-Conformer-BERT to achieve robust word error rate 
  (WER) metrics on spoken Shona.

--------------------------------------------------------------------------------
3. FINE-TUNED SHONA SPEECH SYNTHESIS MODEL (TTS)
--------------------------------------------------------------------------------
* Title:       Shona F5-TTS Acoustic Synthesizer
* Repository:  manassehzw/sna-f5-tts
* Link:        https://huggingface.co/manassehzw/sna-f5-tts
* Description: 
  A fine-tuned acoustic synthesis model based on the F5-TTS architecture (a 
  non-autoregressive flow-matching speech generator). Engineered with a custom 
  Shona grapheme tokenizer, this model performs high-fidelity, natural-sounding 
  text-to-speech synthesis using custom reference voices.

================================================================================
HOW TO UTILISED IN SOURCE CODE
================================================================================
The provided source code monorepo (h400-shona-speech.zip) contains the inference 
and orchestration scripts (located under `wav2vec2-bert-asr/`, `f5-tts/`, and 
`s2s-application/`) configured to pull these models dynamically or connect to 
endpoints running these weights. 

For local setup instructions, please consult the master `README.md` at the root 
of the source code folder.
