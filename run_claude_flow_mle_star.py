"""
執行 Claude-Flow MLE-STAR 完整工作流程
自動化所有步驟：數據準備、模型訓練、評估、報告生成
"""
import subprocess
import sys
import os
import json
from pathlib import Path
from datetime import datetime
import logging

# 設置日誌
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('claude_flow_execution.log')
    ]
)
logger = logging.getLogger(__name__)


class ClaudeFlowWorkflowRunner:
    """
    Claude-Flow MLE-STAR 工作流程執行器
    """

    def __init__(self, mode='standard'):
        """
        Args:
            mode: 'quick' (快速測試), 'standard' (標準), 'advanced' (高品質)
        """
        self.mode = mode
        self.start_time = None
        self.results = {}

        # 配置參數
        self.configs = {
            'quick': {
                'search_iterations': 1,
                'refinement_iterations': 3,
                'max_agents': 4,
                'timeout': 7200000,  # 2小時
                'dataset': 'data/rossmann_prepared_sample.csv'
            },
            'standard': {
                'search_iterations': 5,
                'refinement_iterations': 8,
                'max_agents': 8,
                'timeout': 14400000,  # 4小時
                'dataset': 'data/rossmann_prepared.csv'
            },
            'advanced': {
                'search_iterations': 7,
                'refinement_iterations': 15,
                'max_agents': 12,
                'timeout': 21600000,  # 6小時
                'dataset': 'data/rossmann_prepared.csv'
            }
        }

        self.config = self.configs.get(mode, self.configs['standard'])

    def check_prerequisites(self):
        """檢查前置條件"""
        logger.info("="*80)
        logger.info("CHECKING PREREQUISITES")
        logger.info("="*80)

        checks = []

        # 檢查 Claude API Key
        logger.info("\n[1/5] Checking Claude API key...")
        if os.getenv("ANTHROPIC_API_KEY"):
            logger.info("  ✓ ANTHROPIC_API_KEY found")
            checks.append(True)
        else:
            logger.error("  ✗ ANTHROPIC_API_KEY not set!")
            logger.error("  Please run: export ANTHROPIC_API_KEY='your-claude-api-key'")
            checks.append(False)

        # 檢查 claude-flow 安裝
        logger.info("\n[2/5] Checking claude-flow installation...")
        try:
            result = subprocess.run(
                ["claude-flow", "--version"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                logger.info(f"  ✓ claude-flow installed: {result.stdout.strip()}")
                checks.append(True)
            else:
                raise Exception("claude-flow not working")
        except Exception as e:
            logger.error(f"  ✗ claude-flow not found: {e}")
            logger.error("  Please install: npm install -g @ruvnet/claude-flow")
            checks.append(False)

        # 檢查數據目錄
        logger.info("\n[3/5] Checking data directory...")
        data_dir = Path("data")
        if data_dir.exists():
            logger.info(f"  ✓ Data directory exists: {data_dir}")
            checks.append(True)
        else:
            logger.warning(f"  ⚠ Data directory not found, will create")
            data_dir.mkdir(exist_ok=True)
            checks.append(True)

        # 檢查 Kaggle credentials
        logger.info("\n[4/5] Checking Kaggle credentials...")
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
        if kaggle_json.exists() or (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")):
            logger.info("  ✓ Kaggle credentials found")
            checks.append(True)
        else:
            logger.warning("  ⚠ Kaggle credentials not found")
            logger.warning("  Data will need to be downloaded manually")
            checks.append(True)  # 非必須

        # 檢查輸出目錄
        logger.info("\n[5/5] Checking output directory...")
        output_dir = Path("models/claude_flow_output")
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"  ✓ Output directory ready: {output_dir}")
        checks.append(True)

        logger.info("\n" + "="*80)

        if not all(checks[:2]):  # 前兩個是必須的
            logger.error("❌ Prerequisites check failed!")
            return False

        logger.info("✓ Prerequisites check passed!")
        return True

    def prepare_data(self):
        """準備數據"""
        logger.info("\n" + "="*80)
        logger.info("STEP 1: DATA PREPARATION")
        logger.info("="*80)

        try:
            subprocess.run(
                [sys.executable, "prepare_data_for_claude_flow.py"],
                check=True
            )
            logger.info("✓ Data preparation completed")
            return True
        except Exception as e:
            logger.error(f"✗ Data preparation failed: {e}")
            return False

    def run_claude_flow_mle_star(self):
        """執行 Claude-Flow MLE-STAR 工作流程"""
        logger.info("\n" + "="*80)
        logger.info("STEP 2: CLAUDE-FLOW MLE-STAR WORKFLOW")
        logger.info("="*80)

        logger.info(f"\nMode: {self.mode.upper()}")
        logger.info(f"Configuration:")
        for key, value in self.config.items():
            logger.info(f"  {key}: {value}")

        # 構建命令
        cmd = [
            "claude-flow", "automation", "mle-star",
            "--dataset", self.config['dataset'],
            "--target", "Sales",
            "--output", "models/claude_flow_output/",
            "--name", f"rossmann-sales-{self.mode}",
            "--search-iterations", str(self.config['search_iterations']),
            "--refinement-iterations", str(self.config['refinement_iterations']),
            "--max-agents", str(self.config['max_agents']),
            "--timeout", str(self.config['timeout']),
            "--claude"
        ]

        logger.info(f"\nExecuting command:")
        logger.info(" ".join(cmd))
        logger.info("\n" + "-"*80)
        logger.info("Claude-Flow MLE-STAR is running...")
        logger.info("This will take " + {
            'quick': '30-60 minutes',
            'standard': '2-3 hours',
            'advanced': '4-6 hours'
        }[self.mode])
        logger.info("-"*80)

        try:
            # 執行 Claude-Flow (實時顯示輸出)
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )

            # 實時輸出
            for line in process.stdout:
                print(line, end='')
                logger.info(line.strip())

            process.wait()

            if process.returncode == 0:
                logger.info("\n✓ Claude-Flow MLE-STAR completed successfully")
                return True
            else:
                logger.error(f"\n✗ Claude-Flow MLE-STAR failed with code {process.returncode}")
                return False

        except Exception as e:
            logger.error(f"✗ Claude-Flow execution error: {e}")
            return False

    def run_literature_search(self):
        """執行文獻搜尋（補充 Claude-Flow 的 Web Search Agent）"""
        logger.info("\n" + "="*80)
        logger.info("STEP 3: SUPPLEMENTARY LITERATURE SEARCH")
        logger.info("="*80)

        try:
            code = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

from agents.literature_agent import LiteratureSearchAgent

agent = LiteratureSearchAgent()
results = agent.run()
print(f"Found {results['total_papers']} papers")
"""
            subprocess.run(
                [sys.executable, "-c", code],
                check=True
            )
            logger.info("✓ Literature search completed")
            return True
        except Exception as e:
            logger.warning(f"⚠ Literature search failed: {e}")
            logger.warning("Continuing without supplementary literature...")
            return True  # 非致命錯誤

    def generate_final_report(self):
        """生成最終整合報告"""
        logger.info("\n" + "="*80)
        logger.info("STEP 4: FINAL REPORT GENERATION")
        logger.info("="*80)

        try:
            subprocess.run(
                [sys.executable, "generate_final_report.py"],
                check=True
            )
            logger.info("✓ Final report generated")
            return True
        except Exception as e:
            logger.warning(f"⚠ Report generation failed: {e}")
            logger.warning("Claude-Flow reports are still available")
            return True  # 非致命錯誤

    def print_results(self):
        """輸出結果摘要"""
        logger.info("\n" + "="*80)
        logger.info("WORKFLOW COMPLETED!")
        logger.info("="*80)

        duration = (datetime.now() - self.start_time).total_seconds()
        logger.info(f"\nExecution time: {duration:.2f} seconds ({duration/60:.2f} minutes)")

        logger.info("\n📁 Output Files:")
        logger.info("  Claude-Flow MLE-STAR outputs:")
        logger.info("    - models/claude_flow_output/code/          (完整程式碼)")
        logger.info("    - models/claude_flow_output/models/        (訓練好的模型)")
        logger.info("    - models/claude_flow_output/reports/       (分析報告)")
        logger.info("    - models/claude_flow_output/deployment/    (部署配置)")

        logger.info("\n  Additional outputs:")
        logger.info("    - reports/literature_references.txt        (文獻引用)")
        logger.info("    - reports/sales_analysis_report.html       (最終報告)")

        logger.info("\n📊 Key Deliverables:")
        logger.info("  ✓ 完整可執行程式碼 (Python + Jupyter)")
        logger.info("  ✓ 訓練好的模型 (.pkl)")
        logger.info("  ✓ 專業銷售分析報告 (HTML/PDF)")
        logger.info("  ✓ 視覺化圖表")
        logger.info("  ✓ 文獻引用清單")
        logger.info("  ✓ 部署配置 (Docker, API)")
        logger.info("  ✓ MAPE 評估結果")

        logger.info("\n" + "="*80)

    def run(self):
        """執行完整工作流程"""
        self.start_time = datetime.now()

        logger.info("\n" + "="*80)
        logger.info("ROSSMANN SALES PREDICTION")
        logger.info("Claude-Flow MLE-STAR Automated Workflow")
        logger.info("="*80)
        logger.info(f"Mode: {self.mode.upper()}")
        logger.info(f"Started at: {self.start_time}")
        logger.info("="*80)

        # 步驟 0: 檢查前置條件
        if not self.check_prerequisites():
            logger.error("\n❌ Prerequisites check failed. Please fix the issues above.")
            return False

        # 步驟 1: 準備數據
        if not self.prepare_data():
            logger.error("\n❌ Data preparation failed")
            return False

        # 步驟 2: 執行 Claude-Flow MLE-STAR
        if not self.run_claude_flow_mle_star():
            logger.error("\n❌ Claude-Flow MLE-STAR failed")
            return False

        # 步驟 3: 補充文獻搜尋
        self.run_literature_search()

        # 步驟 4: 生成最終報告
        self.generate_final_report()

        # 步驟 5: 輸出結果
        self.print_results()

        return True


def main():
    """主程式入口"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Run Claude-Flow MLE-STAR workflow for Rossmann Sales Prediction"
    )
    parser.add_argument(
        '--mode',
        choices=['quick', 'standard', 'advanced'],
        default='standard',
        help='Execution mode: quick (30-60min), standard (2-3h), advanced (4-6h)'
    )

    args = parser.parse_args()

    runner = ClaudeFlowWorkflowRunner(mode=args.mode)

    try:
        success = runner.run()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        logger.info("\n\n⚠ Workflow interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n❌ Workflow failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
