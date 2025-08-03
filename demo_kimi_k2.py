"""
Kimi K2 Demo - Full Data Synthesis Pipeline
Demonstrates both iterative refinement and complete data synthesis methodologies
"""

import asyncio
import os
from kimi_k2_pipeline import KimiK2Pipeline
from kimi_k2_synthesis_pipeline import KimiK2SynthesisPipeline


async def run_refinement_demo():
    """Run demo of K2 iterative refinement (original approach)"""
    print("🔄 Kimi K2 Iterative Refinement Demo")
    print("=" * 50)
    print()
    
    # Check if dataset exists
    dataset_path = "./hermes_reasoning_tool_use"
    if not os.path.exists(dataset_path):
        print("❌ Dataset not found!")
        print("Please run: python dataset_load.py")
        return
    
    print("📂 Dataset found, starting refinement demo...")
    print("🔬 Processing 5 samples to demonstrate K2 iterative improvement")
    print()
    
    # Demo configuration - small sample for quick results
    demo_config = {
        'batch_size': 2,
        'max_items': 5,  # Small sample for demo
        'output_dir': 'data/demo_refinement',
        'refiner': {
            'min_quality_threshold': 7.0,
            'max_iterations': 2,  # Limit iterations for demo
            'temperature': 0.3
        }
    }
    
    # Create pipeline
    pipeline = KimiK2Pipeline(demo_config)
    
    try:
        # Run enhancement
        print("🔄 Starting iterative refinement process...")
        report = await pipeline.enhance_dataset(
            dataset_path=dataset_path,
            output_path='data/demo_refinement/kimi_k2_demo.jsonl'
        )
        
        # Display results
        print("\n" + "🎉 Refinement Demo Complete!" + "\n")
        
        stats = report['enhancement_statistics']
        quality = report['quality_analysis']
        
        print("📊 Results Summary:")
        print(f"   • Items processed: {stats['total_items_processed']}")
        print(f"   • Successfully enhanced: {stats['successfully_enhanced']}")
        print(f"   • Success rate: {stats['success_rate']:.1%}")
        print(f"   • Average quality score: {stats['average_quality_score']:.2f}/10")
        print(f"   • Average iterations: {stats['average_iterations_per_item']:.1f}")
        
        print("\n🎯 Quality Distribution:")
        dist = quality['quality_distribution']
        print(f"   • Excellent (9.0+): {dist['excellent']} items")
        print(f"   • Good (7.5+): {dist['good']} items")
        print(f"   • Acceptable (6.0+): {dist['acceptable']} items")
        
        print("\n💡 K2 Iterative Refinement Applied:")
        print("   • ✅ Self-critique and improvement cycles")
        print("   • ✅ Quality-driven enhancement")
        print("   • ✅ Multi-dimensional assessment")
        print("   • ✅ Iterative quality optimization")
        
        print(f"\n📁 Files saved to: data/demo_refinement/")
        
    except Exception as e:
        print(f"❌ Refinement demo failed: {e}")
        print("\nTroubleshooting:")
        print("1. Check your API configuration in config/model_providers.yaml")
        print("2. Ensure the dataset is loaded properly")
        print("3. Check network connectivity")


async def run_synthesis_demo():
    """Run demo of K2 complete data synthesis (new approach)"""
    print("🚀 Kimi K2 Complete Data Synthesis Demo")
    print("=" * 50)
    print()
    
    print("📋 Demonstrating the full K2 three-stage methodology:")
    print("   1. 🔧 Tool Specification Generation")
    print("   2. 👥 Agent & Task Generation") 
    print("   3. 🎭 Trajectory Generation & Filtering")
    print()
    
    # Demo configuration - very small scale for quick demonstration
    demo_config = {
        'domains': ['data_analysis', 'software_development'],
        'target_scale': {
            'tools': 15,        # Generate 15 tools
            'agents': 8,        # Create 8 agent personas
            'tasks': 12,        # Design 12 tasks
            'trajectories': 20  # Synthesize 20 trajectories
        },
        'output_dir': 'data/demo_synthesis',
        'enable_k2_refinement': False,  # Disable for demo speed
        'save_intermediate_results': True
    }
    
    # Create synthesis pipeline
    pipeline = KimiK2SynthesisPipeline(demo_config)
    
    try:
        print("🔄 Starting K2 data synthesis process...")
        print("⏱️  This may take a few minutes...\n")
        
        # Run complete synthesis
        result = await pipeline.synthesize_data()
        
        # Display results
        print("\n" + "🎉 Synthesis Demo Complete!" + "\n")
        
        metadata = result.synthesis_metadata
        stats = metadata['generation_stats']['actual_counts']
        quality = metadata['quality_metrics']
        
        print("📊 Generation Results:")
        print(f"   • Tools: {stats.get('tools', 0)} specifications")
        print(f"   • Agents: {stats.get('agents', 0)} personas")
        print(f"   • Tasks: {stats.get('tasks', 0)} scenarios")
        print(f"   • Trajectories: {stats.get('trajectories', 0)} interactions")
        
        print("\n📈 Quality Metrics:")
        print(f"   • Tool Validation: {quality.get('tool_validation_rate', 0):.1%}")
        print(f"   • Trajectory Success: {quality.get('trajectory_success_rate', 0):.1%}")
        print(f"   • Average Quality: {quality.get('average_trajectory_quality', 0):.2f}/10")
        
        print("\n🎯 K2 Methodology Components:")
        k2_applied = metadata['k2_methodology_applied']
        print(f"   • ✅ Three-Stage Pipeline: {k2_applied['three_stage_pipeline']}")
        print(f"   • ✅ Real+Synthetic Tools: {k2_applied['real_synthetic_tool_mix']}")
        print(f"   • ✅ Multi-Turn Interactions: {k2_applied['multi_turn_interactions']}")
        print(f"   • ✅ Environment Simulation: {k2_applied['environment_simulation']}")
        print(f"   • ✅ Quality Filtering: {k2_applied['quality_filtering']}")
        
        print(f"\n📁 Demo files saved to: data/demo_synthesis/")
        print("   • k2_synthesis_complete.json - Full results")
        print("   • k2_training_data.jsonl - Training-ready format")
        print("   • k2_synthesis_report.md - Analysis report")
        
        print("\n🚀 To run full-scale synthesis:")
        print("   python kimi_k2_synthesis_pipeline.py --scale medium --domains data_analysis software_development financial_analysis")
        
    except Exception as e:
        print(f"❌ Synthesis demo failed: {e}")
        print("\nTroubleshooting:")
        print("1. Check your API configuration in config/model_providers.yaml")
        print("2. Ensure sufficient API rate limits")
        print("3. Check network connectivity")


def show_methodology_info():
    """Show information about the Kimi K2 methodology"""
    print("📖 About Kimi K2 Methodology")
    print("=" * 50)
    print()
    print("Kimi K2 implements TWO complementary approaches:")
    print()
    print("🔄 APPROACH 1: Iterative Refinement")
    print("   • Takes existing responses and improves them through cycles")
    print("   • Self-critique → Enhancement → Validation → Refinement")
    print("   • Quality-driven improvement of individual responses")
    print()
    print("🚀 APPROACH 2: Complete Data Synthesis")
    print("   • Generates entirely new training data from scratch")
    print("   • Three-stage pipeline: Tools → Agents/Tasks → Trajectories")
    print("   • Addresses data scarcity and diversity limitations")
    print()
    print("📋 THREE-STAGE SYNTHESIS PROCESS:")
    print("   Stage 1: 🔧 Tool Specification Generation")
    print("     - Real tools (GitHub, MCP protocols)")  
    print("     - Synthetic tools (LLM-generated)")
    print("     - Domain-specific tool ecosystems")
    print()
    print("   Stage 2: 👥 Agent & Task Generation")
    print("     - Diverse agent personas (novice → expert)")
    print("     - Complex task scenarios (simple → complex)")
    print("     - Optimal agent-task pairings")
    print()
    print("   Stage 3: 🎭 Trajectory Generation & Filtering")
    print("     - Multi-turn user-agent interactions")
    print("     - Realistic tool executions and errors")
    print("     - Comprehensive quality filtering")
    print()
    print("🎯 CORE GOALS:")
    print("   • Coverage: Complete tool-task-user interaction cycles")
    print("   • Realism: Dynamic feedback and environment simulation")
    print("   • Verifiability: Validated correctness and quality")
    print("   • Scale: Millions of high-quality interactions")
    print()
    print("✅ QUALITY ASSURANCE:")
    print("   • Syntax validation (JSON Schema, tool call format)")
    print("   • Semantic validation (intent understanding)")
    print("   • Result validation (task completion, success criteria)")
    print("   • Diversity validation (coverage across scenarios)")


async def main():
    """Main demo interface"""
    print("Welcome to Kimi K2 Tool Call Enhancement & Data Synthesis")
    print()
    
    while True:
        print("Choose an option:")
        print("1. 🔄 Iterative Refinement Demo (improve existing data)")
        print("2. 🚀 Complete Synthesis Demo (generate new data)")
        print("3. 📖 Learn about Kimi K2 Methodology") 
        print("4. 🏃 Run Full-Scale Pipelines")
        print("5. 🚪 Exit")
        print()
        
        choice = input("Enter your choice (1-5): ").strip()
        
        if choice == '1':
            await run_refinement_demo()
            print("\n" + "-" * 60 + "\n")
            
        elif choice == '2':
            await run_synthesis_demo()
            print("\n" + "-" * 60 + "\n")
            
        elif choice == '3':
            show_methodology_info()
            print("\n" + "-" * 60 + "\n")
            
        elif choice == '4':
            print("🏃 To run full-scale pipelines:")
            print()
            print("📈 Iterative Refinement Pipeline:")
            print("   python kimi_k2_pipeline.py --input ./hermes_reasoning_tool_use --batch-size 3")
            print("   Options: --max-items N, --quality-threshold X")
            print()
            print("🚀 Complete Synthesis Pipeline:")
            print("   python kimi_k2_synthesis_pipeline.py --scale medium")
            print("   Scales: demo, small, medium, large")
            print("   Options: --domains, --enable-refinement")
            print("\n" + "-" * 60 + "\n")
            
        elif choice == '5':
            print("👋 Thank you for exploring Kimi K2!")
            break
            
        else:
            print("❌ Invalid choice, please try again\n")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo error: {e}")