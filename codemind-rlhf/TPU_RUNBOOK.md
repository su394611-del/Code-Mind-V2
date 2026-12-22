# CodeMind — GCP 8×V6e TPU Runbook (Japan)

Re-create the 8×V6e TPU instance you previously ran and deleted for cost.
Run everything below in **Cloud Shell** (signed in as your Google account),
or copy the `gcloud` commands into a machine that has `gcloud` authenticated
to your project. **Do not run on a box without GCP auth.**

> This machine (where the pipeline lives) has no GCP credentials, so it cannot
> create or manage the instance. This runbook is for you to execute.

---

## 0. Cost-aware guardrails (do this FIRST)

You deleted the last instance to stop billing. Before re-creating, set hard
limits so it can't quietly bill again:

```powershell
# Set a budget alert on the billing account (UI: Budgets & Alerts, or API).
# Pick a daily cap that matches your training window.
# Replace YOUR_BILLING_ACCOUNT with the real 10-digit billing account ID
# (the "12345" from earlier is a placeholder — find the real ID in
#  IAM & Admin -> Billing -> the account's top-of-page).

# Create a daily-spend alert:
gcloud billing budgets create codemind-v6e-alert \
  --billing-account=YOUR_BILLING_ACCOUNT \
  --display-name="CodeMind V6e daily cap" \
  --amount-value=500 --amount-display-unit=USD \
  --notification-recipients=you@example.com --notification-roles=all \
  --threshold-ratios=0.5,0.8,1.0
```

**V6e pricing is the main line item** (a 8×V6e host is ~$15–20/hr
depending on region; a day of training ≈ $360–480). The CUD reservation,
if any, locks capacity for 1/3 years and has its own cost. Budget alert is
your safety net.

---

## 1. Confirm V6e capacity in Japan (the make-or-break check)

V6e in `asia-northeast1` (nrt) is generally **CUD-only** — you cannot just
attach an open V6e. Since you ran it before, you likely have a CUD
reservation. Confirm it still exists:

```powershell
gcloud config set project CODEMIND_PROJECT_ID      # your real project
gcloud compute reservations list --filter="location=asia-northeast1"
# Look for a V6e reservation. If none -> either it expired, or you used
# a different region/quota last time. If no reservation, creation in nrt
# will fail; pick a region with open V6e capacity or make a reservation.
```

---

## 2. Create the v3Host (8×V6e)

```powershell
gcloud compute v3hosts create codemind-v6e \
  --machine-type=host-v3 \
  --location=asia-northeast1-a \
  --accelerator-type=v6e \
  --accelerator-count=8 \
  --description="CodeMind DPO training - 8x V6e"
```

Console path: **Compute Engine → V3 Hosts → Create** → region
`asia-northeast1` → machine type `host-v3` → accelerator `V6e` × 8.

---

## 3. Attach a VM to the host

```powershell
gcloud compute instances create codemind-v6e-vm \
  --zone=asia-northeast1-a \
  --v3host=codemind-v6e \
  --accelerator-attach-v3host=codemind-v6e \
  --machine-type=c3-standard-88 \
  --image-project=debian-cloud --image-family=debian-12 \
  --boot-disk-type=pd-ssd --boot-disk-size=100GB \
  --network-interface=network-tier=PREMIUM
```

---

## 4. On the instance: stage data + install the stack

```bash
# SSH in, then:
sudo apt update && sudo apt install -y python3.10 python3-pip
pip install torch-xla[tpu] jax transformers datasets trl

# GCS bucket for checkpoint + data (create + upload first):
gcloud storage buckets create gs://codemind-rlhf-data --project=CODEMIND_PROJECT_ID
gcloud storage cp <local>/codemind_sft/final/base/* gs://codemind-rlhf-data/ckpt/
gcloud storage cp <local>/data/*.jsonl gs://codemind-rlhf-data/data/

# Mount or download on the instance:
gsutil -m cp -r gs://codemind-rlhf-data/ckpt/ ./codemind_sft/final/base/
```

---

## 5. Run the per-language DPO training

```bash
# All four languages, sequentially, each -> its own checkpoint dir:
python -m codemind_rlhf train-all --config config-all-languages.json
#   -> checkpoints/codemind-python
#   -> checkpoints/codemind-java
#   -> checkpoints/codemind-javascript
#   -> checkpoints/codemind-typescript

# Or one language at a time:
python -m codemind_rlhf pairs --config config-python.json --pairs-out data/dpo_pairs-python.jsonl
python -m codemind_rlhf train --config config-python.json --pairs-out data/dpo_pairs-python.jsonl
```

The configs default to `device: tpu`, 8 cores, bf16 — matching the host.

---

## 6. Tear down when done (this is the step that saves the bill)

```powershell
gcloud compute instances delete codemind-v6e-vm --zone=asia-northeast1-a
gcloud compute v3hosts delete codemind-v6e --zone=asia-northeast1-a
# Keep the CUD reservation only if you'll reuse it; delete it otherwise:
# gcloud compute reservations delete codemind-v6e-res --zone=asia-northeast1-a
```

**Delete the instance and host the moment training finishes** — that's
the recurring cost. The CUD reservation (if you keep one) has a separate
monthly cost, so delete it too if you won't reuse it.

---

## Quick reference

| Item | Value |
|---|---|
| Project | `CODEMIND_PROJECT_ID` (fill in) |
| Billing | 10-digit ID (find in Billing console; `12345` was a placeholder) |
| Region / zone | `asia-northeast1` / `asia-northeast1-a` |
| Host | `host-v3`, 8× `v6e` |
| VM | `c3-standard-88`, Debian 12 |
| SFT checkpoint | `1/2/7/codemind/checkpoints/codemind_sft/final/base` (Qwen2-1.5B) |
| Output | `checkpoints/codemind-{python,java,javascript,typescript}` |
