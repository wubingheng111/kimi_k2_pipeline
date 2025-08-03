"""
Kimi K2 Data Curator with Real-time Monitoring
实时监控的数据策展系统，用于三阶段数据改进
"""

import time
import json
import threading
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from collections import defaultdict, deque
from tqdm import tqdm
import logging

@dataclass
class ProcessingStats:
    """处理统计信息"""
    total_items: int = 0
    processed_items: int = 0
    successful_items: int = 0
    failed_items: int = 0
    skipped_items: int = 0
    start_time: Optional[datetime] = None
    last_update_time: Optional[datetime] = None
    current_stage: str = "未开始"
    processing_rate: float = 0.0  # items/second
    estimated_remaining: float = 0.0  # seconds
    error_rate: float = 0.0
    
    @property
    def success_rate(self) -> float:
        """成功率"""
        if self.processed_items == 0:
            return 0.0
        return (self.successful_items / self.processed_items) * 100
    
    @property
    def completion_rate(self) -> float:
        """完成率"""
        if self.total_items == 0:
            return 0.0
        return (self.processed_items / self.total_items) * 100
    
    @property
    def elapsed_time(self) -> float:
        """已用时间(秒)"""
        if not self.start_time:
            return 0.0
        return (datetime.now() - self.start_time).total_seconds()

@dataclass
class ErrorInfo:
    """错误信息"""
    timestamp: datetime
    stage: str
    item_id: str
    error_type: str
    error_message: str
    traceback: Optional[str] = None

class DataCurator:
    """
    数据策展curator，提供实时监控和统计功能
    """
    
    def __init__(self, 
                 log_file: Optional[str] = None,
                 stats_update_interval: float = 1.0):
        """
        初始化数据curator
        
        Args:
            log_file: 日志文件路径
            stats_update_interval: 统计更新间隔(秒)
            enable_dashboard: 是否启用dashboard
        """
        self.stats = ProcessingStats()
        self.errors: List[ErrorInfo] = []
        self.stage_stats: Dict[str, ProcessingStats] = {}
        self.processing_history: deque = deque(maxlen=1000)
        
        self.log_file = log_file
        self.stats_update_interval = stats_update_interval
        
        self._setup_logging()
        self._progress_bars = {}
        self._monitoring_thread = None
        self._stop_monitoring = threading.Event()
        
        # 回调函数
        self.on_item_processed: Optional[Callable] = None
        self.on_stage_changed: Optional[Callable] = None
        self.on_error: Optional[Callable] = None
    
    def _setup_logging(self):
        """设置日志"""
        self.logger = logging.getLogger(__name__)
        if self.log_file:
            handler = logging.FileHandler(self.log_file)
            formatter = logging.Formatter(
                '%(asctime)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
    
    def start_monitoring(self, total_items: int, stages: List[str]):
        """
        开始监控
        
        Args:
            total_items: 总数据量
            stages: 处理阶段列表
        """
        self.stats.total_items = total_items
        self.stats.start_time = datetime.now()
        self.stats.current_stage = stages[0] if stages else "未知"
        
        # 为每个阶段创建统计
        for stage in stages:
            self.stage_stats[stage] = ProcessingStats(
                total_items=total_items,
                start_time=datetime.now(),
                current_stage=stage
            )
            
        # 创建进度条
        for stage in stages:
            self._progress_bars[stage] = tqdm(
                total=total_items,
                desc=f"🔄 {stage}",
                position=len(self._progress_bars),
                leave=True,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}'
            )
        
        # 启动监控线程
        self._start_monitoring_thread()
        
        self.logger.info(f"开始监控 - 总数据量: {total_items}, 阶段: {stages}")
        print(f"\n🚀 开始Kimi K2数据处理 - 总计 {total_items} 条数据")
        print(f"📊 处理阶段: {' → '.join(stages)}")
    
    def _start_monitoring_thread(self):
        """启动监控线程"""
        def monitor():
            while not self._stop_monitoring.wait(self.stats_update_interval):
                self._update_stats()
                self._save_stats_snapshot()
        
        self._monitoring_thread = threading.Thread(target=monitor, daemon=True)
        self._monitoring_thread.start()
    
    def update_stage(self, stage: str):
        """更新当前处理阶段"""
        old_stage = self.stats.current_stage
        self.stats.current_stage = stage
        
        if self.on_stage_changed:
            self.on_stage_changed(old_stage, stage)
        
        print(f"\n📍 切换到阶段: {stage}")
        self.logger.info(f"切换阶段: {old_stage} → {stage}")
    
    def record_success(self, stage: str, item_id: str, processing_time: float = 0.0):
        """记录成功处理"""
        self.stats.processed_items += 1
        self.stats.successful_items += 1
        
        if stage in self.stage_stats:
            self.stage_stats[stage].processed_items += 1
            self.stage_stats[stage].successful_items += 1
        
        # 更新进度条
        if stage in self._progress_bars:
            self._progress_bars[stage].update(1)
            self._progress_bars[stage].set_postfix({
                'Success': f"{self.stats.success_rate:.1f}%",
                'Speed': f"{self._calculate_processing_rate():.1f}/s"
            })
        
        # 记录处理历史
        self.processing_history.append({
            'timestamp': datetime.now(),
            'stage': stage,
            'item_id': item_id,
            'status': 'success',
            'processing_time': processing_time
        })
        
        if self.on_item_processed:
            self.on_item_processed(item_id, stage, 'success')
    
    def record_failure(self, stage: str, item_id: str, error: Exception, traceback_str: Optional[str] = None):
        """记录失败处理"""
        self.stats.processed_items += 1
        self.stats.failed_items += 1
        
        if stage in self.stage_stats:
            self.stage_stats[stage].processed_items += 1
            self.stage_stats[stage].failed_items += 1
        
        # 记录错误信息
        error_info = ErrorInfo(
            timestamp=datetime.now(),
            stage=stage,
            item_id=item_id,
            error_type=type(error).__name__,
            error_message=str(error),
            traceback=traceback_str
        )
        self.errors.append(error_info)
        
        # 更新进度条
        if stage in self._progress_bars:
            self._progress_bars[stage].update(1)
            self._progress_bars[stage].set_postfix({
                'Success': f"{self.stats.success_rate:.1f}%",
                'Errors': len(self.errors),
                'Speed': f"{self._calculate_processing_rate():.1f}/s"
            })
        
        # 记录处理历史
        self.processing_history.append({
            'timestamp': datetime.now(),
            'stage': stage,
            'item_id': item_id,
            'status': 'failed',
            'error': str(error)
        })
        
        self.logger.error(f"处理失败 - 阶段: {stage}, 项目: {item_id}, 错误: {error}")
        
        if self.on_error:
            self.on_error(item_id, stage, error)
    
    def record_skip(self, stage: str, item_id: str, reason: str = ""):
        """记录跳过处理"""
        self.stats.processed_items += 1
        self.stats.skipped_items += 1
        
        if stage in self.stage_stats:
            self.stage_stats[stage].processed_items += 1
            self.stage_stats[stage].skipped_items += 1
        
        # 更新进度条
        if stage in self._progress_bars:
            self._progress_bars[stage].update(1)
            self._progress_bars[stage].set_postfix({
                'Success': f"{self.stats.success_rate:.1f}%",
                'Skipped': self.stats.skipped_items,
                'Speed': f"{self._calculate_processing_rate():.1f}/s"
            })
        
        self.logger.info(f"跳过处理 - 阶段: {stage}, 项目: {item_id}, 原因: {reason}")
    
    def _calculate_processing_rate(self) -> float:
        """计算处理速率"""
        if self.stats.elapsed_time == 0:
            return 0.0
        return self.stats.processed_items / self.stats.elapsed_time
    
    def _update_stats(self):
        """更新统计信息"""
        self.stats.last_update_time = datetime.now()
        self.stats.processing_rate = self._calculate_processing_rate()
        
        # 计算预估剩余时间
        if self.stats.processing_rate > 0:
            remaining_items = self.stats.total_items - self.stats.processed_items
            self.stats.estimated_remaining = remaining_items / self.stats.processing_rate
        
        # 计算错误率
        if self.stats.processed_items > 0:
            self.stats.error_rate = (self.stats.failed_items / self.stats.processed_items) * 100
    
    def _save_stats_snapshot(self):
        """保存统计快照"""
        if not self.log_file:
            return
        
        snapshot = {
            'timestamp': datetime.now().isoformat(),
            'stats': asdict(self.stats),
            'stage_stats': {k: asdict(v) for k, v in self.stage_stats.items()},
            'recent_errors': [asdict(e) for e in self.errors[-10:]]  # 最近10个错误
        }
        
        snapshot_file = Path(self.log_file).with_suffix('.stats.json')
        with open(snapshot_file, 'w', encoding='utf-8') as f:
            json.dump(snapshot, f, ensure_ascii=False, indent=2, default=str)
    
    def get_summary(self) -> Dict[str, Any]:
        """获取处理摘要"""
        self._update_stats()
        
        summary = {
            'overall': asdict(self.stats),
            'stages': {k: asdict(v) for k, v in self.stage_stats.items()},
            'recent_errors': [asdict(e) for e in self.errors[-5:]],
            'performance': {
                'processing_rate': self.stats.processing_rate,
                'success_rate': self.stats.success_rate,
                'error_rate': self.stats.error_rate,
                'estimated_completion': datetime.now().timestamp() + self.stats.estimated_remaining if self.stats.estimated_remaining > 0 else None
            }
        }
        
        return summary
    
    def print_summary(self):
        """打印处理摘要"""
        print("\n" + "="*80)
        print("📊 Kimi K2 数据处理摘要")
        print("="*80)
        
        print(f"⏱️  总用时: {self.stats.elapsed_time:.1f}秒")
        print(f"📈 处理速率: {self.stats.processing_rate:.2f} 条/秒")
        print(f"✅ 成功率: {self.stats.success_rate:.1f}%")
        print(f"❌ 错误率: {self.stats.error_rate:.1f}%")
        
        print(f"\n📊 数据统计:")
        print(f"   总数据量: {self.stats.total_items}")
        print(f"   已处理: {self.stats.processed_items}")
        print(f"   成功: {self.stats.successful_items}")
        print(f"   失败: {self.stats.failed_items}")
        print(f"   跳过: {self.stats.skipped_items}")
        
        if self.stats.estimated_remaining > 0:
            print(f"⏳ 预估剩余时间: {self.stats.estimated_remaining:.1f}秒")
        
        # 分阶段统计
        print(f"\n🔄 分阶段统计:")
        for stage, stats in self.stage_stats.items():
            print(f"   {stage}: {stats.successful_items}/{stats.processed_items} "
                  f"(成功率: {stats.success_rate:.1f}%)")
        
        # 最近错误
        if self.errors:
            print(f"\n❌ 最近错误 (显示最后3个):")
            for error in self.errors[-3:]:
                print(f"   [{error.timestamp.strftime('%H:%M:%S')}] "
                      f"{error.stage}: {error.error_type} - {error.error_message}")
        
        print("="*80)
    
    def finish_monitoring(self):
        """结束监控"""
        self._stop_monitoring.set()
        
        if self._monitoring_thread and self._monitoring_thread.is_alive():
            self._monitoring_thread.join(timeout=5.0)
        
        # 关闭进度条
        for pbar in self._progress_bars.values():
            pbar.close()
        
        # 保存最终统计
        self._save_stats_snapshot()
        
        # 打印最终摘要
        self.print_summary()
        
        self.logger.info("监控结束")
        print("\n🎉 数据处理完成！")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.finish_monitoring()


class ProgressReporter:
    """进度报告器，用于集成到现有pipeline中"""
    
    def __init__(self, curator: DataCurator):
        self.curator = curator
    
    def report_progress(self, stage: str, item_id: str, status: str, **kwargs):
        """报告进度"""
        if status == 'success':
            self.curator.record_success(stage, item_id, kwargs.get('processing_time', 0.0))
        elif status == 'failed':
            error = kwargs.get('error', Exception("未知错误"))
            traceback_str = kwargs.get('traceback')
            self.curator.record_failure(stage, item_id, error, traceback_str)
        elif status == 'skipped':
            reason = kwargs.get('reason', "")
            self.curator.record_skip(stage, item_id, reason)
    
    def update_stage(self, stage: str):
        """更新阶段"""
        self.curator.update_stage(stage)