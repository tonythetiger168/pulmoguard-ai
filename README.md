# PulmoGuard AI

**AI + LLM + Agent + LDCT 肺癌篩檢全流程智能平台**

結合 3D 影像 AI（CADe/CADx）、大型語言模型（LLM）與智慧代理（Agent），覆蓋低劑量電腦斷層（LDCT）肺癌篩檢的完整臨床路徑：掃描 → 結節偵測 → 惡性表徵 → 報告生成 → 追蹤管理 → 陽性轉介。

---

## 為什麼是 PulmoGuard？

| 全球現況 | PulmoGuard 的差異化 |
|---|---|
| FDA 已核准 eyonis LCS、RevealAI-Lung（僅偵測與表徵） | 結節追蹤管理自動化（Agent 排程，全球產品空白帶） |
| NLST 以歐美吸菸男性為主 | 台灣不吸菸女性肺腺癌族群適配 |
| 無台灣本土 AI+LDCT 成本效益證據 | 首份本土經濟學研究（ISPOR 格式） |

## 系統架構

```
L4 人機協作層   PACS 整合介面 / 醫師審核工作台
L3 Agent 層    追蹤管理 / 召回排程 / 報告品管 / 試驗招募
L2 LLM 層     本地部署醫療微調模型 + RAG（台灣肺癌指引）
L1 影像 AI 層  CADe 偵測 / CADx radiomics / nnU-Net 分割
L0 資料層     DICOM / PACS / 去識別化管線
```

## Repo 結構

```
pulmoguard-ai/
├── configs/           # 訓練組態（YAML）
├── src/
│   ├── preprocess/    # DICOM→NIfTI→patch 前處理管線
│   ├── datasets/      # MONAI Dataset（LUNA16/LIDC）
│   ├── models/        # 3D CNN / DenseNet / nnU-Net
│   ├── cadx/          # radiomics + 風險模型
│   └── agents/        # PulmoGuard 智能體（影像判讀助理）；追蹤管理 Agent（M12+）
├── scripts/           # download_tcia.py / train_baseline.py
├── data/              # raw/（DICOM，gitignored）processed/
├── docs/              # 計劃書 / 執行手冊 / 資料庫目錄
├── tests/  notebooks/  runs/
├── Dockerfile  requirements.txt
```

## Quickstart

```bash
# 1. 環境（二擇一）
pip install -r requirements.txt
# 或
docker build -t lung-ai . && docker run --gpus all -it -v $(pwd):/app lung-ai

# 2. 最小試跑資料：LUNA16 subset0（89 例，6.8 GB，CC BY 4.0）
bash scripts/download_luna16.sh data/luna16 0

# 3. 前處理 → 預訓練偵測器 FROC/CPM → 假陽性削減 baseline
python -m src.preprocess.pipeline --luna_root data/luna16 --out data/processed --subsets 0
python -m scripts.eval_monai_detector --luna_root data/luna16 --subset 0
python -m scripts.train_baseline --meta data/processed/meta.csv --npy_dir data/processed/npy

# 在 RunPod 一鍵跑完（跑完自動關機）：見 docs/RunPod_最小試跑手冊.md
bash scripts/runpod_pilot.sh

# 4. 正式驗證：先單一 fold，再 nnDetection 10-fold → CPM
```

CI 以合成資料驗證：重採樣幾何、世界座標→體素換算、病人層級切分、FROC/CPM 計算，以及前處理→訓練→續跑的端到端流程。合成資料上的數字不代表真實效能。

## Lung-RADS 結構化報告（原型）

把影像模型的輸出轉成 Lung-RADS v2022 基線分級報告（中英），CPU 即可執行：

```bash
python -m scripts.make_lungrads_report --detections examples/lungrads/detections.json \
    --malignancy examples/lungrads/candidate_scores.csv --seg examples/lungrads/segmentation_mock.json \
    --out runs/reports
```

- 分級只看量測數字與型態（`src/report/lungrads.py`）；AI 惡性度不會自動升級，只提示醫師評估 4X。
- 報告每一句都帶 `sources` 欄位，指回偵測器、LUNA25、分割模型的數字。
- `--llm openai` 可接任何 OpenAI 相容服務（vLLM、llama.cpp、Ollama，或日後的 HeliosLM server）潤飾病人說明；
  若 LLM 新增數字、改分級或出現確診字眼，會自動回退到規則模板。
- LIDC 分割仍在訓練，範例分割為 mock，報告會標註。
- 追蹤檢查：`--tracks <tracks.csv>`（NLST 序列影像追蹤輸出，範例 `examples/lungrads/tracks_demo.csv`）會套用
  實性結節的新生、增大（平均直徑 >1.5 mm）與穩定降級規則；無法對位的結節退回基線規則。

## PulmoGuard 智能體（影像判讀助理）

把現有影像模型當成工具：一份 LDCT（可加前次影像）→ 偵測 → 分割 → 惡性度 →（對位、增大、新生）→
規則式 Lung-RADS 報告 → 可以用中文或英文追問。LLM 只負責查事實和白話解釋，不能新增任何發現。

```bash
bash scripts/fetch_agent_models.sh          # 第一次：偵測器、LUNA25、LIDC 分割權重 → models/（約 0.5 GB）
python -m scripts.pulmoguard_agent analyze --scan now.nii.gz --prior last_year.nii.gz --days 365 --out runs/agent/case1
python -m scripts.pulmoguard_agent chat --case runs/agent/case1                  # 互動追問
# 本機 LLM（RTX 4060 8 GB 可用 4-bit）：ollama pull gemma4:e4b，再加 --llm openai
PULMOGUARD_LLM_MODEL=gemma4:e4b python -m scripts.pulmoguard_agent chat --case runs/agent/case1 --llm openai
# 沒有影像、只有模型輸出（CPU）：
python -m scripts.pulmoguard_agent analyze --tracks examples/lungrads/tracks_demo.csv --series demo-T1 --out runs/agent/demo
```

- 分析流程固定（`src/agents/imaging.py`），不讓 LLM 決定要跑哪個模型，小模型也不會漏步驟；每一步寫進 `agent_log.jsonl`。
- 追問時 LLM 只能呼叫唯讀工具：`get_exam_summary`、`get_nodule`、`get_followup_plan`、`explain_lungrads`、`get_limitations`。
  後端不支援 tool calling 時，自動改成把事實放進提示。
- 回答守門（`src/agents/qa.py`）：出現事實裡沒有的數字、本病例沒有的 Lung-RADS 分級、或確診字眼 → 改用規則式回答。
  問到咳血、呼吸困難、胸痛時，一律先提醒立即就醫。
- 8 GB 顯卡：影像模型依序載入、用完釋放；LLM 在影像分析結束後才呼叫。HeliosLM 有 OpenAI 相容 server 後設定
  `PULMOGUARD_LLM_BASE_URL` / `PULMOGUARD_LLM_MODEL` 即可換上。

## 開發路線圖

| 階段 | 里程碑 |
|---|---|
| M0–2 | LUNA16 baseline（本 repo 目前位置） |
| M3–9 | CADe（nnDetection）＋分割（nnU-Net） |
| M8–14 | CADx radiomics 風險模型（LIDC 惡性度序數） |
| M10–16 | LLM 報告模組（本地模型 + RAG） |
| M12–18 | **Agent 追蹤管理模組**（零監管障礙，最快商轉） |
| M18+ | TFDA → FDA 510(k)（predicate: eyonis LCS K251474） |

## 訓練花費（RunPod）

每次訓練在 RunPod GPU pod 上執行（另有容器磁碟約 $0.03–0.04/h），跑完把結果推回 `pilot-results` 分支後刪除 pod。下表在每次訓練結束後更新實際花費（美元）。

| 資料集／階段 | GPU 與時薪 | 狀態 | 預估 | 實際 |
|---|---|---|---:|---:|
| LUNA16 最小試跑（6 輪；預訓練偵測器 CPM 0.888） | Community 3090 $0.22/h、Secure L4 $0.59/h 等 | ✅ 完成 | $1–3 | **$2.2** |
| LUNA25 惡性風險模型：第 1 次（解壓錯誤） | Secure 4090 $0.89/h，72 分鐘 | ❌ 失敗 | $2–3（上限約 $4.5） | **$1.07** |
| LUNA25 惡性風險模型：第 2 次（5-fold OOF AUC 0.874，6,163 結節） | Secure L4 $0.59/h，122 分鐘 | ✅ 完成 | — | **$1.21** |
| LUNA25 惡性風險模型：第 3 次（儲存權重；OOF AUC 0.865，權重見 release luna25-20261103_0849） | Secure 4090 $0.89/h，97 分鐘＋開機 | ✅ 完成 | — | **$1.5** |
| LUNA16 假陽性削減（subset 0–4；val AUC 0.967） | Secure 3090 $0.50/h，約 86 分鐘 | ✅ 完成 | $2–3 | **$0.72** |
| LUNA16 偵測器＋假陽性削減串接（CPM 0.888 → 0.807，偵測器單獨較佳） | Community 4090 $0.34/h，84 分鐘＋失敗重試 19 分鐘 | ✅ 完成 | — | **$0.59** |
| LIDC-IDRI nnU-Net：第 1 次（全肺，未學到） | Community 3090 $0.22/h，約 13 小時 | ❌ 失敗 | $8–11（整個 LIDC 階段） | **$3.3** |
| LIDC-IDRI nnU-Net：第 2 次（pip 安裝失敗） | — ，約 1 分鐘 | ❌ 失敗 | — | **約 $0** |
| LIDC-IDRI nnU-Net：第 3 次（全肺，watchdog 停止） | Secure 3090 $0.50/h，3.1 小時 | ❌ 停止 | — | **$1.6** |
| LIDC-IDRI nnU-Net：第 4 次（64 mm ROI 分割，fold 0；權重見 release lidc-nnunet-20261103_0855） | Secure 3090 $0.50/h，18.4 小時 | ✅ 完成 | — | **$9.2** |
| NLST 外部驗證（564 位不在 LUNA25 的病人，沿用 LUNA25 權重；patient AUC 0.876，95% CI 0.836–0.912） | Secure 4090 $0.89/h，57 分鐘；另有 RTX PRO 4500 $0.72/h 試跑與失敗約 $0.45 | ✅ 完成 | — | **$1.3** |
| 模型升級第 1 輪：偵測器 TTA | — | ✅ 完成 | — | **$0.85** |
| 模型升級第 1 輪：MedicalNet 預訓練骨幹（LUNA25） | — | ✅ 完成 | — | **$0.69** |
| LIDC-IDRI nnU-Net ResEnc-M 250 epochs（val Dice 0.797，預設 0.792） | Secure L4 $0.59/h，13.6 小時 | ✅ 完成 | 約 $9 | **$9.4** |
| NLST 縱向進展（1 年癌症 AUC：有前次掃描 0.884、單次 0.881） | 含一台遺失的 4090 pod 約 $3.2 | ✅ 完成（超出 $15 上限） | $8–14 | **$16.7** |
| **合計** | | | — | **$50.3**（至 2026-11-15） |

## 文件

- [提案計劃書](docs/AI_LLM_Agent_LDCT_提案計劃書.md) — 策略層（30 個月、預算、團隊）
- [研發執行手冊](docs/研發執行手冊_資料管線與申請範本.md) — 戰術層（管線規格＋CDAS 範本）
- [RunPod 最小試跑手冊](docs/RunPod_最小試跑手冊.md) — 約 US$1–3 跑通整條管線
- [全球資料庫目錄](docs/global_lung_ai_databases.csv) — 17 個訓練資料庫

## 聲明

本專案處於研究開發階段，所有模型輸出僅供研究用途，不構成醫療診斷建議。臨床使用前須通過 IRB 審查與 TFDA/FDA 取證。

## License

程式碼：Apache-2.0（見 LICENSE）。模型權重與資料依各資料集授權另議。
