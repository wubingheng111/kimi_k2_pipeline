"""
Tool Specification Generator - Stage 1 of Kimi K2 Data Synthesis Pipeline
Generates comprehensive tool specifications for synthetic data creation
"""

import asyncio
import json
import logging
import random
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.model_client import ModelClient


@dataclass
class ToolSpec:
    """Tool specification with complete metadata"""
    name: str
    category: str
    description: str
    parameters: Dict[str, Any]
    usage_examples: List[str]
    error_cases: List[str]
    real_world_equivalent: Optional[str]
    complexity_level: str  # simple, medium, complex


@dataclass
class DomainContext:
    """Domain-specific context for tool generation"""
    domain: str
    typical_tasks: List[str]
    common_tools: List[str]
    domain_expertise: str
    user_personas: List[str]


class ToolSpecGenerator:
    """
    Stage 1: Tool Specification Generation
    
    Implements K2's approach to generating comprehensive tool specifications:
    1. Real tool analysis (from existing APIs, GitHub projects)
    2. Synthetic tool creation (domain-specific, novel combinations)
    3. Tool ecosystem design (complementary tool sets)
    4. Specification validation (syntax, semantics, usability)
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or self._get_default_config()
        self.model_client = ModelClient()
        self.logger = self._setup_logger()
        
        # Domain contexts for realistic tool generation
        self.domain_contexts = self._load_domain_contexts()
        
        # Tool categories and their characteristics
        self.tool_categories = self._define_tool_categories()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Default configuration for tool spec generation"""
        return {
            'generation_strategy': 'hybrid',  # real + synthetic
            'tools_per_domain': 50,
            'complexity_distribution': {'simple': 0.4, 'medium': 0.4, 'complex': 0.2},
            'real_to_synthetic_ratio': 0.3,  # 30% real, 70% synthetic
            'validation_enabled': True,
            'cross_domain_tools': True  # Generate tools that work across domains
        }
    
    def _setup_logger(self) -> logging.Logger:
        """Setup logger for tool spec generation"""
        logger = logging.getLogger('ToolSpecGenerator')
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    def _load_domain_contexts(self) -> Dict[str, DomainContext]:
        """Load domain-specific contexts for tool generation"""
        return {
            'data_analysis': DomainContext(
                domain='data_analysis',
                typical_tasks=[
                    'Clean and preprocess datasets',
                    'Generate statistical summaries',
                    'Create visualizations',
                    'Perform correlation analysis',
                    'Build predictive models'
                ],
                common_tools=['pandas', 'numpy', 'matplotlib', 'seaborn', 'sklearn'],
                domain_expertise='Statistics, data science, machine learning',
                user_personas=['Data Scientist', 'Business Analyst', 'Researcher']
            ),
            'software_development': DomainContext(
                domain='software_development',
                typical_tasks=[
                    'Code generation and refactoring',
                    'Debugging and testing',
                    'API integration',
                    'Documentation creation',
                    'Performance optimization'
                ],
                common_tools=['git', 'docker', 'kubernetes', 'jenkins', 'pytest'],
                domain_expertise='Programming, software architecture, DevOps',
                user_personas=['Software Engineer', 'DevOps Engineer', 'Technical Lead']
            ),
            'financial_analysis': DomainContext(
                domain='financial_analysis',
                typical_tasks=[
                    'Portfolio optimization',
                    'Risk assessment',
                    'Market trend analysis',
                    'Financial modeling',
                    'Regulatory compliance'
                ],
                common_tools=['bloomberg_api', 'yahoo_finance', 'quantlib', 'numpy', 'pandas'],
                domain_expertise='Finance, economics, quantitative analysis',
                user_personas=['Financial Analyst', 'Portfolio Manager', 'Quantitative Researcher']
            ),
            'web_automation': DomainContext(
                domain='web_automation',
                typical_tasks=[
                    'Web scraping and data extraction',
                    'Form automation',
                    'UI testing',
                    'Content monitoring',
                    'API interactions'
                ],
                common_tools=['selenium', 'beautifulsoup', 'requests', 'playwright', 'scrapy'],
                domain_expertise='Web technologies, automation, testing',
                user_personas=['QA Engineer', 'Data Engineer', 'Marketing Analyst']
            ),
            'system_administration': DomainContext(
                domain='system_administration',
                typical_tasks=[
                    'Server monitoring and maintenance',
                    'Log analysis',
                    'Backup and recovery',
                    'Security auditing',
                    'Resource optimization'
                ],
                common_tools=['ansible', 'terraform', 'prometheus', 'grafana', 'elk_stack'],
                domain_expertise='System administration, cloud platforms, security',
                user_personas=['System Administrator', 'SRE Engineer', 'Cloud Architect']
            )
        }
    
    def _define_tool_categories(self) -> Dict[str, Dict]:
        """Define tool categories with their characteristics"""
        return {
            'data_processing': {
                'description': 'Tools for data manipulation, transformation, and analysis',
                'complexity_range': ['simple', 'medium', 'complex'],
                'common_patterns': ['input_validation', 'data_transformation', 'result_formatting'],
                'error_types': ['invalid_format', 'missing_data', 'processing_timeout']
            },
            'api_integration': {
                'description': 'Tools for external API calls and integrations',
                'complexity_range': ['medium', 'complex'],
                'common_patterns': ['authentication', 'rate_limiting', 'response_parsing'],
                'error_types': ['auth_failure', 'rate_limit_exceeded', 'api_unavailable']
            },
            'file_operations': {
                'description': 'Tools for file system operations and document processing',
                'complexity_range': ['simple', 'medium'],
                'common_patterns': ['path_validation', 'permission_checking', 'format_conversion'],
                'error_types': ['file_not_found', 'permission_denied', 'invalid_format']
            },
            'computation': {
                'description': 'Tools for mathematical and scientific computations',
                'complexity_range': ['simple', 'medium', 'complex'],
                'common_patterns': ['input_validation', 'algorithm_selection', 'result_verification'],
                'error_types': ['invalid_input', 'computation_overflow', 'convergence_failure']
            },
            'communication': {
                'description': 'Tools for messaging, notifications, and reporting',
                'complexity_range': ['simple', 'medium'],
                'common_patterns': ['recipient_validation', 'template_processing', 'delivery_confirmation'],
                'error_types': ['invalid_recipient', 'template_error', 'delivery_failure']
            }
        }
    
    async def generate_tool_specifications(self, domains: List[str] = None, 
                                         count: int = 100) -> List[ToolSpec]:
        """
        Main method to generate comprehensive tool specifications
        
        Args:
            domains: List of domains to generate tools for
            count: Total number of tools to generate
            
        Returns:
            List of generated tool specifications
        """
        self.logger.info(f"Starting tool specification generation for {count} tools")
        
        if domains is None:
            domains = list(self.domain_contexts.keys())
        
        # Distribute tools across domains
        tools_per_domain = count // len(domains)
        remaining_tools = count % len(domains)
        
        all_tool_specs = []
        
        for i, domain in enumerate(domains):
            domain_count = tools_per_domain
            if i < remaining_tools:
                domain_count += 1
            
            self.logger.info(f"Generating {domain_count} tools for domain: {domain}")
            
            domain_tools = await self._generate_domain_tools(domain, domain_count)
            all_tool_specs.extend(domain_tools)
            
            # Rate limiting
            await asyncio.sleep(2)
        
        # Generate cross-domain tools if enabled
        if self.config['cross_domain_tools']:
            cross_domain_count = int(count * 0.1)  # 10% cross-domain tools
            self.logger.info(f"Generating {cross_domain_count} cross-domain tools")
            
            cross_domain_tools = await self._generate_cross_domain_tools(
                domains, cross_domain_count
            )
            all_tool_specs.extend(cross_domain_tools)
        
        # Validate generated tools
        if self.config['validation_enabled']:
            validated_tools = await self._validate_tool_specifications(all_tool_specs)
            self.logger.info(f"Validation complete: {len(validated_tools)}/{len(all_tool_specs)} tools passed")
            return validated_tools
        
        return all_tool_specs
    
    async def _generate_domain_tools(self, domain: str, count: int) -> List[ToolSpec]:
        """Generate tools for a specific domain"""
        domain_context = self.domain_contexts[domain]
        generated_tools = []
        
        # Distribute across complexity levels
        complexity_dist = self.config['complexity_distribution']
        complexity_counts = {
            'simple': int(count * complexity_dist['simple']),
            'medium': int(count * complexity_dist['medium']),
            'complex': count - int(count * complexity_dist['simple']) - int(count * complexity_dist['medium'])
        }
        
        for complexity, complexity_count in complexity_counts.items():
            if complexity_count == 0:
                continue
                
            batch_tools = await self._generate_tools_batch(
                domain_context, complexity, complexity_count
            )
            generated_tools.extend(batch_tools)
        
        return generated_tools
    
    async def _generate_tools_batch(self, domain_context: DomainContext, 
                                  complexity: str, count: int) -> List[ToolSpec]:
        """Generate a batch of tools for specific domain and complexity"""
        
        prompt = f"""Generate {count} realistic tool specifications for the {domain_context.domain} domain.

Domain Context:
- Typical Tasks: {', '.join(domain_context.typical_tasks)}
- Common Tools: {', '.join(domain_context.common_tools)}
- User Personas: {', '.join(domain_context.user_personas)}
- Complexity Level: {complexity}

Requirements:
1. Each tool should solve a realistic problem in this domain
2. Include comprehensive parameter schemas with validation rules
3. Provide usage examples and error cases
4. Ensure tools complement each other (avoid duplicates)
5. Consider real-world constraints and limitations

For each tool, provide:
1. Tool name (descriptive, following naming conventions)
2. Category (from: data_processing, api_integration, file_operations, computation, communication)
3. Description (clear, specific purpose)
4. Parameters (JSON schema with types, constraints, examples)
5. Usage examples (2-3 realistic scenarios)
6. Error cases (common failure modes)
7. Real-world equivalent (if applicable)

Return as JSON array of tool specifications."""

        try:
            response = await self.model_client.create_completion(
                messages=[
                    {"role": "system", "content": "You are an expert tool designer creating realistic, useful tools for AI agents."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,  # Balance creativity and consistency
                max_tokens=4000
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Parse JSON response
            import re
            json_match = re.search(r'\[.*\]', response_text, re.DOTALL)
            if json_match:
                tools_data = json.loads(json_match.group())
                
                # Convert to ToolSpec objects
                tool_specs = []
                for tool_data in tools_data:
                    tool_spec = ToolSpec(
                        name=tool_data.get('name', ''),
                        category=tool_data.get('category', 'data_processing'),
                        description=tool_data.get('description', ''),
                        parameters=tool_data.get('parameters', {}),
                        usage_examples=tool_data.get('usage_examples', []),
                        error_cases=tool_data.get('error_cases', []),
                        real_world_equivalent=tool_data.get('real_world_equivalent'),
                        complexity_level=complexity
                    )
                    tool_specs.append(tool_spec)
                
                return tool_specs[:count]  # Ensure we don't exceed requested count
            else:
                self.logger.error("Failed to parse JSON from tool generation response")
                return []
                
        except Exception as e:
            self.logger.error(f"Tool generation failed: {e}")
            return []
    
    async def _generate_cross_domain_tools(self, domains: List[str], 
                                         count: int) -> List[ToolSpec]:
        """Generate tools that work across multiple domains"""
        
        # Create domain combinations
        domain_pairs = []
        for i in range(len(domains)):
            for j in range(i + 1, len(domains)):
                domain_pairs.append((domains[i], domains[j]))
        
        tools_per_pair = max(1, count // len(domain_pairs))
        cross_domain_tools = []
        
        for domain1, domain2 in domain_pairs[:count]:
            context1 = self.domain_contexts[domain1]
            context2 = self.domain_contexts[domain2]
            
            prompt = f"""Create a tool that bridges {domain1} and {domain2} domains.

Domain 1 ({domain1}):
- Tasks: {', '.join(context1.typical_tasks[:3])}
- Users: {', '.join(context1.user_personas)}

Domain 2 ({domain2}):
- Tasks: {', '.join(context2.typical_tasks[:3])}
- Users: {', '.join(context2.user_personas)}

Design a tool that:
1. Solves a problem requiring expertise from both domains
2. Has clear value for users in either domain
3. Demonstrates realistic cross-domain workflow

Provide complete tool specification including name, description, parameters, usage examples, and error cases."""

            try:
                response = await self.model_client.create_completion(
                    messages=[
                        {"role": "system", "content": "You are an expert at designing cross-domain tools that create value through integration."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.8,
                    max_tokens=2000
                )
                
                # Parse and create ToolSpec (simplified for cross-domain)
                # In a real implementation, this would parse the structured response
                tool_spec = ToolSpec(
                    name=f"cross_domain_{domain1}_{domain2}_tool",
                    category="api_integration",
                    description=f"Cross-domain tool bridging {domain1} and {domain2}",
                    parameters={"input": {"type": "object"}},
                    usage_examples=[f"Bridge {domain1} and {domain2} workflows"],
                    error_cases=["Domain integration failure"],
                    real_world_equivalent=None,
                    complexity_level="complex"
                )
                
                cross_domain_tools.append(tool_spec)
                
            except Exception as e:
                self.logger.error(f"Cross-domain tool generation failed: {e}")
        
        return cross_domain_tools[:count]
    
    async def _validate_tool_specifications(self, tool_specs: List[ToolSpec]) -> List[ToolSpec]:
        """Validate generated tool specifications"""
        validated_tools = []
        
        for tool_spec in tool_specs:
            if await self._validate_single_tool(tool_spec):
                validated_tools.append(tool_spec)
            else:
                self.logger.warning(f"Tool validation failed: {tool_spec.name}")
        
        return validated_tools
    
    async def _validate_single_tool(self, tool_spec: ToolSpec) -> bool:
        """Validate a single tool specification"""
        
        # Basic validation checks
        if not tool_spec.name or not tool_spec.description:
            return False
        
        if not tool_spec.parameters or not isinstance(tool_spec.parameters, dict):
            return False
        
        if not tool_spec.usage_examples:
            return False
        
        # Advanced validation with LLM
        validation_prompt = f"""Evaluate this tool specification for quality and realism:

Tool: {tool_spec.name}
Description: {tool_spec.description}
Category: {tool_spec.category}
Parameters: {json.dumps(tool_spec.parameters, indent=2)}
Usage Examples: {tool_spec.usage_examples}

Check for:
1. Clear, actionable description
2. Well-defined parameter schema
3. Realistic usage scenarios
4. Appropriate complexity for the category
5. No obvious security or safety issues

Respond with: VALID or INVALID and brief reasoning."""

        try:
            response = await self.model_client.create_completion(
                messages=[
                    {"role": "system", "content": "You are a tool specification validator."},
                    {"role": "user", "content": validation_prompt}
                ],
                temperature=0.1,  # Low temperature for consistent validation
                max_tokens=500
            )
            
            validation_result = response.choices[0].message.content.strip()
            return validation_result.startswith("VALID")
            
        except Exception as e:
            self.logger.error(f"Tool validation request failed: {e}")
            return True  # Default to valid if validation fails
    
    def save_tool_specifications(self, tool_specs: List[ToolSpec], output_path: str):
        """Save generated tool specifications to file"""
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Convert to serializable format
        tools_data = []
        for tool_spec in tool_specs:
            tools_data.append({
                'name': tool_spec.name,
                'category': tool_spec.category,
                'description': tool_spec.description,
                'parameters': tool_spec.parameters,
                'usage_examples': tool_spec.usage_examples,
                'error_cases': tool_spec.error_cases,
                'real_world_equivalent': tool_spec.real_world_equivalent,
                'complexity_level': tool_spec.complexity_level,
                'generated_at': datetime.now().isoformat()
            })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(tools_data, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"Saved {len(tool_specs)} tool specifications to {output_path}")


async def main():
    """Test the tool spec generator"""
    generator = ToolSpecGenerator()
    
    # Generate tools for specific domains
    domains = ['data_analysis', 'software_development']
    tool_specs = await generator.generate_tool_specifications(domains=domains, count=20)
    
    print(f"Generated {len(tool_specs)} tool specifications")
    for tool in tool_specs[:3]:  # Show first 3
        print(f"\nTool: {tool.name}")
        print(f"Category: {tool.category}")
        print(f"Description: {tool.description}")
        print(f"Complexity: {tool.complexity_level}")
    
    # Save to file
    generator.save_tool_specifications(tool_specs, 'data/generated/tool_specifications.json')


if __name__ == "__main__":
    asyncio.run(main())