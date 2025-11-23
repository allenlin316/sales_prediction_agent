# AI Agent 自動化工作流程說明

## 概述

本專案實作了兩種執行模式：

1. **標準自動化模式** (`main.py`) - 預定義的自動化流程
2. **AI 智能決策模式** (`ai_orchestrator.py`) - AI Agent 驅動的自適應流程 ⭐

## AI Agent 智能決策模式 (推薦)

### 核心特色

此模式實現了類似 **claude-flow MLE-STAR** 的智能工作流程，AI Agent 會：

✅ **自主分析數據特徵**並決定最佳前處理策略
✅ **智能選擇模型**基於數據大小和複雜度
✅ **動態調整參數**根據中間結果
✅ **生成商業建議**基於性能分析
✅ **記錄所有決策**提供完整的可追溯性

### AI 決策引擎架構

```
AIOrchestrator
    │
    ├─ AIDecisionEngine (智能決策核心)
    │   ├─ analyze_data_characteristics()     # 分析數據特徵
    │   ├─ select_models_to_train()           # 選擇模型
    │   ├─ analyze_training_results()         # 分析訓練結果
    │   └─ generate_recommendations()         # 生成建議
    │
    └─ run_intelligent_pipeline()
        ├─ Phase 1: Discovery & Foundation
        ├─ Phase 2: Analysis & Refinement
        ├─ Phase 3: Ensemble & Validation
        └─ Phase 4: Production Deployment
```

### 工作流程階段

#### Phase 1: Discovery & Foundation (探索與基礎)

**AI 決策點 1：數據特徵分析**
```python
# AI 會分析：
- 數據規模 (是否需要降低特徵複雜度)
- 時間跨度 (決定 lag 特徵的週期)
- 缺失值模式 (選擇填補策略)

# 自動決策：
if data_size > 500000:
    → 啟用所有特徵工程
elif data_size < 50000:
    → 降低複雜度避免過擬合
```

**輸出：**
- 智能調整的 lag periods
- 智能調整的 rolling windows
- 決策理由的完整記錄

#### Phase 2: Analysis & Refinement (分析與優化)

**AI 決策點 2：模型選擇**
```python
# AI 會評估：
- 計算資源限制
- 數據規模
- 特徵維度

# 自動決策：
if data_size > 1000000:
    → 優先使用 LightGBM (速度優化)
elif data_size < 100000:
    → 訓練所有模型進行比較
```

**AI 決策點 3：訓練結果分析**
```python
# AI 會判斷：
- 模型性能差距
- 是否需要 ensemble
- 是否需要進一步優化

# 自動決策：
if mape_difference < 0.5%:
    → 建議使用 ensemble 方法
if best_mape > 15%:
    → 建議額外特徵工程
```

#### Phase 3: Ensemble & Validation (集成與驗證)

**AI 決策點 4：商業建議生成**
```python
# AI 會根據性能生成：
- 戰略建議 (Strategic)
- 營運建議 (Operational)
- 技術建議 (Technical)

# 範例決策：
if MAPE < 10%:
    → [HIGH] 部署自動化庫存管理
else:
    → [MEDIUM] 預測用於規劃，需人工審核
```

#### Phase 4: Production Deployment (生產部署)

- 生成包含 AI 決策的完整報告
- 儲存決策歷史 (`ai_decisions.json`)
- 提供可追溯的決策理由

## 使用方式

### AI 智能決策模式

```bash
# 使用 AI Agent 驅動的智能工作流程
python ai_orchestrator.py
```

**優點：**
- ✅ AI 自主決策，適應不同數據特徵
- ✅ 自動優化流程，減少人工干預
- ✅ 完整決策記錄，可追溯每個選擇
- ✅ 生成智能商業建議
- ✅ 類似 claude-flow MLE-STAR 的方法論

### 標準自動化模式

```bash
# 使用預定義的自動化流程
python main.py
```

**特點：**
- 固定的特徵工程參數
- 訓練所有模型
- 適合已知場景的快速執行

## AI 決策輸出

執行 AI 模式後，會產生：

### 1. AI 決策記錄 (`reports/ai_decisions.json`)

```json
[
  {
    "stage": "data_analysis",
    "timestamp": "2025-11-19T16:45:00",
    "decisions": {
      "lag_periods": [1, 7, 14, 30],
      "rolling_windows": [7, 14, 30],
      "reasoning": [
        "Large dataset detected (1017209 rows). Enabling all feature engineering...",
        "Long time series detected (942 days). Enabling long-term lag features..."
      ]
    }
  },
  {
    "stage": "model_selection",
    "timestamp": "2025-11-19T16:50:00",
    "decisions": {
      "xgboost": true,
      "lightgbm": true,
      "random_forest": false,
      "reasoning": [
        "Large dataset: LightGBM is optimized for speed...",
        "High-dimensional feature space (45 features)..."
      ]
    }
  }
]
```

### 2. AI 建議報告

包含在主報告中：
- **戰略建議**：高層決策指導
- **營運建議**：日常運作優化
- **技術建議**：系統改進方向

### 3. 執行日誌 (`reports/ai_orchestrator.log`)

完整記錄 AI 的推理過程和決策理由

## 比較：兩種模式

| 特性 | 標準自動化 (`main.py`) | AI 智能決策 (`ai_orchestrator.py`) |
|------|----------------------|----------------------------------|
| **決策方式** | 預定義規則 | AI 推理與適應 |
| **參數調整** | 固定配置 | 動態調整 |
| **模型選擇** | 全部訓練 | 智能篩選 |
| **適應性** | 低 | 高 |
| **可解釋性** | 中等 | 高 (含決策理由) |
| **執行時間** | 固定 | 可能更優化 |
| **適用場景** | 標準化分析 | 探索性分析、生產環境 |

## AI 決策範例

### 範例 1：小數據集

```
AI REASONING:
  - Small dataset detected (35000 rows).
    Reducing complexity to avoid overfitting.
  - Short time series detected (180 days).
    Using shorter lag periods.

DECISIONS:
  - Lag features: [1, 7, 14]
  - Rolling windows: [7, 14]
```

### 範例 2：大數據集

```
AI REASONING:
  - Large dataset detected (1017209 rows).
    Enabling all feature engineering to capture complex patterns.
  - Long time series detected (942 days).
    Enabling long-term lag features to capture seasonal patterns.

DECISIONS:
  - Lag features: [1, 7, 14, 30]
  - Rolling windows: [7, 14, 30]
```

### 範例 3：模型性能分析

```
AI REASONING:
  - Models have similar performance (MAPE difference: 0.3%).
    Ensemble methods could improve results.
  - Excellent MAPE of 4.82% achieved.
    Model is production-ready.

RECOMMENDATIONS:
  [HIGH] Deploy automated inventory management
    Reasoning: With 4.82% MAPE, predictions are reliable
               for automated decision-making
```

## 與 claude-flow MLE-STAR 的對應

| MLE-STAR 階段 | 本專案實作 |
|--------------|-----------|
| **Phase 1: Discovery** | Literature Search + Data Analysis |
| **Phase 2: Refinement** | AI-Guided Model Selection + Training |
| **Phase 3: Ensemble** | Performance Analysis + Recommendations |
| **Phase 4: Deployment** | Report Generation + Model Saving |

## 技術實作細節

### AI 決策引擎

```python
class AIDecisionEngine:
    """
    實作智能決策邏輯：
    - 分析數據特徵
    - 推理最佳策略
    - 生成可解釋的決策
    - 記錄決策歷史
    """

    def analyze_data_characteristics(self, exploration_report):
        # 基於數據規模、時間跨度等做出決策

    def select_models_to_train(self, data_size, num_features):
        # 基於計算資源和數據複雜度選擇模型

    def analyze_training_results(self, training_history):
        # 分析訓練結果，決定是否需要 ensemble

    def generate_recommendations(self, evaluation_results):
        # 生成商業建議
```

### 決策流程

1. **數據驅動**：所有決策基於實際數據特徵
2. **推理透明**：每個決策都有明確的理由
3. **自適應**：根據中間結果調整策略
4. **可追溯**：完整記錄所有決策過程

## 優勢

相比傳統自動化流程，AI Agent 模式提供：

1. **智能適應**：自動適應不同數據特徵
2. **資源優化**：避免不必要的計算
3. **決策透明**：清楚解釋每個選擇的理由
4. **持續學習**：可以基於歷史決策改進
5. **商業價值**：直接生成可執行的建議

## 未來擴展

可以進一步增強 AI 決策能力：

1. **整合 LLM API**：使用 Claude/GPT API 進行更深層推理
2. **強化學習**：基於歷史結果優化決策策略
3. **多目標優化**：平衡準確度、速度、資源消耗
4. **自動化 A/B 測試**：比較不同策略的效果
5. **實時監控與調整**：部署後持續優化

## 總結

**AI Agent 智能決策模式** (`ai_orchestrator.py`) 實現了真正的自主化機器學習流程：

- ✅ **不只是自動化**，而是**智能化**
- ✅ **不只是執行**，而是**推理與決策**
- ✅ **不只是結果**，而是**理由與建議**

這符合 **claude-flow MLE-STAR** 的核心理念：
> "Don't guess, search. Don't optimize everything, focus. Don't average models, orchestrate them."

立即體驗：
```bash
python ai_orchestrator.py
```
