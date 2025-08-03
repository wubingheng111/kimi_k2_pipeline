"""
Kimi K2 Tool Call Enhancement Pipeline
Main pipeline implementing Kimi K2's iterative refinement methodology
"""

import asyncio
import json
import argparse
import logging
import os
from typing import Dict, List, Any, Optional
from datetime import datetime
from datasets import load_from_disk

from core.kimi_k2_refiner import KimiK2Refiner
from prompts.tool_call_prompts import ToolCallPrompts


class KimiK2Pipeline:
    """
    Kimi K2 Tool Call Enhancement Pipeline
    
    Core Philosophy:
    - Start with existing responses (from open-source datasets)
    - Apply iterative refinement through self-critique
    - Generate higher-quality responses through multiple improvement cycles
    - Focus on reasoning depth and tool usage precision
    
    This embodies Kimi K2's key insight: better data comes from iterative improvement,
    not just generating more data.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or self._get_default_config()
        self.refiner = KimiK2Refiner(self.config.get('refiner', {}))
        self.logger = self._setup_logger()
        
        # Pipeline statistics
        self.stats = {
            'start_time': None,
            'end_time': None,
            'total_processed': 0,
            'successfully_enhanced': 0,
            'average_quality_improvement': 0.0,
            'average_iterations_per_item': 0.0
        }
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Default pipeline configuration"""
        return {
            'batch_size': 2,  # Small batches to manage API limits
            'max_items': None,  # Process all items if None
            'output_dir': 'data/enhanced',
            'save_intermediate': True,
            'quality_threshold': 7.5,
            'refiner': {
                'min_quality_threshold': 7.5,
                'improvement_threshold': 1.0,
                'max_iterations': 3,
                'temperature': 0.2
            }
        }
    
    def _setup_logger(self) -> logging.Logger:
        """Setup pipeline logger"""
        logger = logging.getLogger('KimiK2Pipeline')
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            # Console handler
            console_handler = logging.StreamHandler()
            console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            console_handler.setFormatter(console_formatter)
            logger.addHandler(console_handler)
            
            # File handler
            os.makedirs('logs', exist_ok=True)
            file_handler = logging.FileHandler('logs/kimi_k2_pipeline.log')
            file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            file_handler.setFormatter(file_formatter)
            logger.addHandler(file_handler)
        
        return logger
    
    async def enhance_dataset(self, dataset_path: str, output_path: str = None) -> Dict[str, Any]:
        """
        Main enhancement pipeline
        
        Args:
            dataset_path: Path to the input dataset (HuggingFace format)
            output_path: Path to save enhanced dataset
            
        Returns:
            Enhancement results and statistics
        """
        self.stats['start_time'] = datetime.now()
        self.logger.info("Starting Kimi K2 enhancement pipeline")
        
        # Load dataset
        self.logger.info(f"Loading dataset from {dataset_path}")
        dataset = load_from_disk(dataset_path)
        train_data = dataset['train']
        
        # Prepare data for processing
        items_to_process = list(train_data)
        if self.config['max_items']:
            items_to_process = items_to_process[:self.config['max_items']]
        
        self.logger.info(f"Processing {len(items_to_process)} items")
        
        # Convert to dict format for easier processing
        data_items = []
        for item in items_to_process:
            data_items.append({
                'conversations': item['conversations'],
                'tools': item['tools'],
                'task': item['task'],
                'category': item['category'],
                'source': item['source'],
                'scenario_category': item['scenario_category']
            })
        
        # Apply Kimi K2 refinement
        self.logger.info("Starting iterative refinement process")
        enhanced_items = await self.refiner.batch_refine(
            data_items, 
            batch_size=self.config['batch_size']
        )
        
        # Calculate statistics
        self._calculate_final_statistics(enhanced_items)
        
        # Save results
        if output_path is None:
            output_path = os.path.join(self.config['output_dir'], 'kimi_k2_enhanced.jsonl')
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self._save_enhanced_dataset(enhanced_items, output_path)
        
        # Generate report
        report = self._generate_enhancement_report(enhanced_items, output_path)
        
        self.stats['end_time'] = datetime.now()
        self.logger.info("Enhancement pipeline completed successfully")
        
        return report
    
    def _calculate_final_statistics(self, enhanced_items: List[Dict]):
        """Calculate final enhancement statistics"""
        self.stats['total_processed'] = len(enhanced_items)
        
        quality_improvements = []
        total_iterations = 0
        successfully_enhanced = 0
        
        for item in enhanced_items:
            metadata = item.get('kimi_k2_metadata', {})
            if metadata:
                quality_score = metadata.get('final_quality_score', 0)
                iterations = metadata.get('refinement_iterations', 0)
                
                if quality_score > 7.0:  # Consider successful if quality > 7.0
                    successfully_enhanced += 1
                    quality_improvements.append(quality_score)
                
                total_iterations += iterations
        
        self.stats['successfully_enhanced'] = successfully_enhanced
        self.stats['average_quality_improvement'] = sum(quality_improvements) / len(quality_improvements) if quality_improvements else 0
        self.stats['average_iterations_per_item'] = total_iterations / len(enhanced_items) if enhanced_items else 0
    
    def _save_enhanced_dataset(self, enhanced_items: List[Dict], output_path: str):
        """Save enhanced dataset in JSONL format"""
        self.logger.info(f"Saving enhanced dataset to {output_path}")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in enhanced_items:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        self.logger.info(f"Saved {len(enhanced_items)} enhanced items")
    
    def _generate_enhancement_report(self, enhanced_items: List[Dict], output_path: str) -> Dict[str, Any]:
        """Generate comprehensive enhancement report"""
        report = {
            'pipeline_info': {
                'methodology': 'Kimi K2 Iterative Refinement',
                'start_time': self.stats['start_time'].isoformat(),
                'end_time': self.stats['end_time'].isoformat(),
                'duration_minutes': (self.stats['end_time'] - self.stats['start_time']).total_seconds() / 60,
                'config': self.config
            },
            'enhancement_statistics': {
                'total_items_processed': self.stats['total_processed'],
                'successfully_enhanced': self.stats['successfully_enhanced'],
                'success_rate': self.stats['successfully_enhanced'] / self.stats['total_processed'] if self.stats['total_processed'] > 0 else 0,
                'average_quality_score': self.stats['average_quality_improvement'],
                'average_iterations_per_item': self.stats['average_iterations_per_item']
            },
            'quality_analysis': self._analyze_quality_distribution(enhanced_items),
            'methodology_insights': {
                'kimi_k2_principles_applied': [
                    'Iterative self-refinement',
                    'Quality-driven improvement',
                    'Multi-dimensional assessment',
                    'Systematic enhancement cycles'
                ],
                'key_improvements': [
                    'Enhanced reasoning depth',
                    'Improved tool usage precision',
                    'Better parameter validation',
                    'Comprehensive error handling'
                ]
            },
            'output_files': {
                'enhanced_dataset': output_path,
                'report': output_path.replace('.jsonl', '_report.json')
            }
        }
        
        # Save report
        report_path = output_path.replace('.jsonl', '_report.json')
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        # Save human-readable summary
        summary_path = output_path.replace('.jsonl', '_summary.md')
        self._save_markdown_summary(report, summary_path)
        
        return report
    
    def _analyze_quality_distribution(self, enhanced_items: List[Dict]) -> Dict[str, Any]:
        """Analyze quality score distribution"""
        quality_scores = []
        iteration_counts = []
        improvement_counts = []
        
        for item in enhanced_items:
            metadata = item.get('kimi_k2_metadata', {})
            if metadata:
                quality_scores.append(metadata.get('final_quality_score', 0))
                iteration_counts.append(metadata.get('refinement_iterations', 0))
                improvement_counts.append(metadata.get('improvements_applied', 0))
        
        if not quality_scores:
            return {'error': 'No quality scores available'}
        
        return {
            'quality_distribution': {
                'excellent': sum(1 for s in quality_scores if s >= 9.0),
                'good': sum(1 for s in quality_scores if 7.5 <= s < 9.0),
                'acceptable': sum(1 for s in quality_scores if 6.0 <= s < 7.5),
                'needs_improvement': sum(1 for s in quality_scores if s < 6.0)
            },
            'average_scores': {
                'quality': sum(quality_scores) / len(quality_scores),
                'iterations': sum(iteration_counts) / len(iteration_counts),
                'improvements': sum(improvement_counts) / len(improvement_counts)
            },
            'score_ranges': {
                'min_quality': min(quality_scores),
                'max_quality': max(quality_scores),
                'quality_std': self._calculate_std(quality_scores)
            }
        }
    
    def _calculate_std(self, values: List[float]) -> float:
        """Calculate standard deviation"""
        if not values:
            return 0.0
        
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance ** 0.5
    
    def _save_markdown_summary(self, report: Dict, summary_path: str):
        """Save human-readable markdown summary"""
        pipeline_info = report['pipeline_info']
        stats = report['enhancement_statistics']
        quality = report['quality_analysis']
        
        markdown_content = f"""# Kimi K2 Enhancement Report

## 📊 Pipeline Summary

- **Methodology**: {pipeline_info['methodology']}
- **Processing Time**: {pipeline_info['duration_minutes']:.1f} minutes
- **Items Processed**: {stats['total_items_processed']}
- **Success Rate**: {stats['success_rate']:.1%}
- **Average Quality Score**: {stats['average_quality_score']:.2f}/10
- **Average Iterations**: {stats['average_iterations_per_item']:.1f}

## 🎯 Quality Distribution

- **Excellent (9.0+)**: {quality['quality_distribution']['excellent']} items
- **Good (7.5-8.9)**: {quality['quality_distribution']['good']} items  
- **Acceptable (6.0-7.4)**: {quality['quality_distribution']['acceptable']} items
- **Needs Improvement (<6.0)**: {quality['quality_distribution']['needs_improvement']} items

## 🔄 Kimi K2 Methodology Applied

### Core Principles:
- ✅ Iterative self-refinement
- ✅ Quality-driven improvement  
- ✅ Multi-dimensional assessment
- ✅ Systematic enhancement cycles

### Key Improvements:
- 🧠 Enhanced reasoning depth
- 🔧 Improved tool usage precision
- ✔️ Better parameter validation
- 🛡️ Comprehensive error handling

## 📈 Results

The Kimi K2 methodology successfully enhanced {stats['successfully_enhanced']} out of {stats['total_items_processed']} items, achieving an overall success rate of {stats['success_rate']:.1%}.

Average quality improvement: **{stats['average_quality_score']:.2f}/10**

---
*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
        
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(markdown_content)
        
        self.logger.info(f"Summary report saved to {summary_path}")


async def main():
    """Command line interface for the pipeline"""
    parser = argparse.ArgumentParser(description='Kimi K2 Tool Call Enhancement Pipeline')
    parser.add_argument('--input', required=True, help='Path to input dataset')
    parser.add_argument('--output', help='Path to output enhanced dataset')
    parser.add_argument('--batch-size', type=int, default=2, help='Batch size for processing')
    parser.add_argument('--max-items', type=int, help='Maximum items to process (for testing)')
    parser.add_argument('--quality-threshold', type=float, default=7.5, help='Quality threshold')
    
    args = parser.parse_args()
    
    # Create configuration
    config = {
        'batch_size': args.batch_size,
        'max_items': args.max_items,
        'refiner': {
            'min_quality_threshold': args.quality_threshold
        }
    }
    
    # Initialize and run pipeline
    pipeline = KimiK2Pipeline(config)
    
    try:
        print("🚀 Starting Kimi K2 Enhancement Pipeline")
        print(f"📂 Input: {args.input}")
        print(f"📊 Batch size: {args.batch_size}")
        if args.max_items:
            print(f"🎯 Max items: {args.max_items}")
        print(f"⭐ Quality threshold: {args.quality_threshold}")
        print()
        
        # Run enhancement
        report = await pipeline.enhance_dataset(args.input, args.output)
        
        # Display results
        print("\n" + "="*60)
        print("🎉 Enhancement Complete!")
        print("="*60)
        
        stats = report['enhancement_statistics']
        print(f"📊 Processed: {stats['total_items_processed']} items")
        print(f"✅ Successfully Enhanced: {stats['successfully_enhanced']} items")
        print(f"📈 Success Rate: {stats['success_rate']:.1%}")
        print(f"⭐ Average Quality: {stats['average_quality_score']:.2f}/10")
        print(f"🔄 Average Iterations: {stats['average_iterations_per_item']:.1f}")
        
        print(f"\n📁 Output Files:")
        for name, path in report['output_files'].items():
            print(f"   {name}: {path}")
        
        print(f"\n💡 The Kimi K2 methodology successfully improved data quality through:")
        for principle in report['methodology_insights']['kimi_k2_principles_applied']:
            print(f"   • {principle}")
            
    except Exception as e:
        print(f"❌ Pipeline failed: {e}")
        logging.exception("Pipeline execution failed")
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(asyncio.run(main()))