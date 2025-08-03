"""
Agent & Task Generator - Stage 2 of Kimi K2 Data Synthesis Pipeline
Generates diverse agents and complex tasks for synthetic data creation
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
from core.tool_spec_generator import ToolSpec


@dataclass
class AgentPersona:
    """Agent persona with specific characteristics"""
    name: str
    role: str
    expertise_level: str  # novice, intermediate, expert
    personality_traits: List[str]
    preferred_tools: List[str]
    working_style: str  # cautious, efficient, creative, methodical
    communication_style: str
    domain_knowledge: Dict[str, str]


@dataclass
class TaskSpec:
    """Task specification with evaluation criteria"""
    id: str
    title: str
    description: str
    complexity: str  # simple, medium, complex
    domain: str
    required_tools: List[str]
    optional_tools: List[str]
    success_criteria: List[str]
    evaluation_metrics: Dict[str, Any]
    time_constraints: Optional[str]
    context_requirements: List[str]


@dataclass
class AgentTaskPair:
    """Agent-Task pairing with compatibility assessment"""
    agent: AgentPersona
    task: TaskSpec
    compatibility_score: float
    expected_challenges: List[str]
    learning_objectives: List[str]


class AgentTaskGenerator:
    """
    Stage 2: Agent & Task Generation
    
    Implements K2's approach to creating diverse agents and tasks:
    1. Agent Persona Generation - Create agents with distinct characteristics
    2. Task Design - From simple to complex, domain-specific to cross-domain
    3. Agent-Task Pairing - Optimize for learning and evaluation diversity
    4. Scenario Planning - Design realistic interaction scenarios
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or self._get_default_config()
        self.model_client = ModelClient()
        self.logger = self._setup_logger()
        
        # Predefined personality and working style templates
        self.personality_templates = self._load_personality_templates()
        self.working_styles = self._load_working_styles()
        self.communication_styles = self._load_communication_styles()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Default configuration for agent and task generation"""
        return {
            'agents_per_domain': 10,
            'tasks_per_complexity': 20,
            'personality_diversity': True,
            'cross_domain_tasks': True,
            'expertise_distribution': {'novice': 0.3, 'intermediate': 0.5, 'expert': 0.2},
            'complexity_distribution': {'simple': 0.4, 'medium': 0.4, 'complex': 0.2},
            'evaluation_difficulty': 'adaptive'  # adaptive, strict, lenient
        }
    
    def _setup_logger(self) -> logging.Logger:
        """Setup logger for agent task generation"""
        logger = logging.getLogger('AgentTaskGenerator')
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    def _load_personality_templates(self) -> Dict[str, List[str]]:
        """Load personality trait templates"""
        return {
            'analytical': [
                'detail-oriented', 'systematic', 'logical', 'methodical', 'thorough'
            ],
            'creative': [
                'innovative', 'flexible', 'imaginative', 'experimental', 'open-minded'
            ],
            'collaborative': [
                'team-oriented', 'communicative', 'supportive', 'diplomatic', 'inclusive'
            ],
            'results-driven': [
                'goal-oriented', 'efficient', 'decisive', 'competitive', 'ambitious'
            ],
            'cautious': [
                'risk-averse', 'careful', 'deliberate', 'conservative', 'security-focused'
            ],
            'adaptive': [
                'flexible', 'learning-oriented', 'resilient', 'versatile', 'curious'
            ]
        }
    
    def _load_working_styles(self) -> Dict[str, str]:
        """Load working style descriptions"""
        return {
            'methodical': 'Follows structured approaches, plans ahead, prefers step-by-step processes',
            'efficient': 'Focuses on speed and optimization, seeks shortcuts, minimizes effort',
            'creative': 'Explores alternative solutions, thinks outside the box, embraces experimentation',
            'cautious': 'Double-checks work, considers risks, prefers proven methods',
            'collaborative': 'Seeks input from others, shares knowledge, builds on team insights',
            'independent': 'Works autonomously, trusts own judgment, self-reliant problem solving'
        }
    
    def _load_communication_styles(self) -> Dict[str, str]:
        """Load communication style descriptions"""
        return {
            'direct': 'Clear, concise communication; gets straight to the point',
            'detailed': 'Provides comprehensive explanations and context',
            'questioning': 'Asks clarifying questions, seeks deeper understanding',
            'supportive': 'Encouraging and helpful tone, offers assistance',
            'technical': 'Uses precise terminology, focuses on technical accuracy',
            'casual': 'Informal and friendly approach, uses everyday language'
        }
    
    async def generate_agents(self, tool_specs: List[ToolSpec], 
                            domains: List[str], count: int = 50) -> List[AgentPersona]:
        """
        Generate diverse agent personas based on available tools and domains
        
        Args:
            tool_specs: Available tool specifications
            domains: Target domains for agents
            count: Number of agents to generate
            
        Returns:
            List of generated agent personas
        """
        self.logger.info(f"Generating {count} agent personas for domains: {domains}")
        
        agents = []
        agents_per_domain = count // len(domains)
        remaining_agents = count % len(domains)
        
        # Group tools by domain and category
        domain_tools = self._group_tools_by_domain(tool_specs, domains)
        
        for i, domain in enumerate(domains):
            domain_count = agents_per_domain
            if i < remaining_agents:
                domain_count += 1
            
            domain_agents = await self._generate_domain_agents(
                domain, domain_tools.get(domain, []), domain_count
            )
            agents.extend(domain_agents)
        
        # Generate cross-domain agents
        if self.config.get('cross_domain_agents', True):
            cross_domain_count = int(count * 0.1)
            cross_domain_agents = await self._generate_cross_domain_agents(
                tool_specs, domains, cross_domain_count
            )
            agents.extend(cross_domain_agents)
        
        return agents
    
    async def generate_tasks(self, tool_specs: List[ToolSpec], agents: List[AgentPersona],
                           domains: List[str], count: int = 100) -> List[TaskSpec]:
        """
        Generate diverse tasks based on available tools and agent capabilities
        
        Args:
            tool_specs: Available tool specifications
            agents: Available agent personas
            domains: Target domains for tasks
            count: Number of tasks to generate
            
        Returns:
            List of generated task specifications
        """
        self.logger.info(f"Generating {count} tasks for domains: {domains}")
        
        tasks = []
        
        # Distribute tasks across complexity levels
        complexity_dist = self.config['complexity_distribution']
        complexity_counts = {
            'simple': int(count * complexity_dist['simple']),
            'medium': int(count * complexity_dist['medium']),
            'complex': count - int(count * complexity_dist['simple']) - int(count * complexity_dist['medium'])
        }
        
        for complexity, complexity_count in complexity_counts.items():
            if complexity_count == 0:
                continue
            
            # Further distribute across domains
            tasks_per_domain = complexity_count // len(domains)
            remaining_tasks = complexity_count % len(domains)
            
            for i, domain in enumerate(domains):
                domain_count = tasks_per_domain
                if i < remaining_tasks:
                    domain_count += 1
                
                domain_tasks = await self._generate_domain_tasks(
                    domain, tool_specs, agents, complexity, domain_count
                )
                tasks.extend(domain_tasks)
        
        # Generate cross-domain tasks
        if self.config['cross_domain_tasks']:
            cross_domain_count = int(count * 0.15)
            cross_domain_tasks = await self._generate_cross_domain_tasks(
                tool_specs, agents, domains, cross_domain_count
            )
            tasks.extend(cross_domain_tasks)
        
        return tasks
    
    async def create_agent_task_pairs(self, agents: List[AgentPersona], 
                                    tasks: List[TaskSpec]) -> List[AgentTaskPair]:
        """
        Create optimal agent-task pairings for diverse training scenarios
        
        Args:
            agents: Available agent personas
            tasks: Available task specifications
            
        Returns:
            List of agent-task pairs with compatibility assessment
        """
        self.logger.info(f"Creating agent-task pairs from {len(agents)} agents and {len(tasks)} tasks")
        
        pairs = []
        
        for task in tasks:
            # Find compatible agents for each task
            compatible_agents = await self._find_compatible_agents(task, agents)
            
            # Create pairs with different compatibility levels
            for agent, compatibility_score in compatible_agents[:3]:  # Top 3 compatible agents
                pair = await self._create_agent_task_pair(agent, task, compatibility_score)
                pairs.append(pair)
        
        return pairs
    
    def _group_tools_by_domain(self, tool_specs: List[ToolSpec], 
                              domains: List[str]) -> Dict[str, List[ToolSpec]]:
        """Group tools by their primary domain"""
        domain_tools = {domain: [] for domain in domains}
        
        for tool in tool_specs:
            # Simple domain mapping based on tool category and description
            for domain in domains:
                if domain.replace('_', ' ') in tool.description.lower():
                    domain_tools[domain].append(tool)
                    break
            else:
                # Default to first domain if no match
                if domains:
                    domain_tools[domains[0]].append(tool)
        
        return domain_tools
    
    async def _generate_domain_agents(self, domain: str, available_tools: List[ToolSpec],
                                    count: int) -> List[AgentPersona]:
        """Generate agents for a specific domain"""
        
        # Create expertise distribution
        expertise_dist = self.config['expertise_distribution']
        expertise_counts = {
            'novice': int(count * expertise_dist['novice']),
            'intermediate': int(count * expertise_dist['intermediate']),
            'expert': count - int(count * expertise_dist['novice']) - int(count * expertise_dist['intermediate'])
        }
        
        agents = []
        
        for expertise, expertise_count in expertise_counts.items():
            if expertise_count == 0:
                continue
            
            batch_agents = await self._generate_agents_batch(
                domain, available_tools, expertise, expertise_count
            )
            agents.extend(batch_agents)
        
        return agents
    
    async def _generate_agents_batch(self, domain: str, available_tools: List[ToolSpec],
                                   expertise: str, count: int) -> List[AgentPersona]:
        """Generate a batch of agents for specific domain and expertise"""
        
        tool_names = [tool.name for tool in available_tools]
        tool_categories = list(set(tool.category for tool in available_tools))
        
        prompt = f"""Generate {count} diverse agent personas for the {domain} domain with {expertise} expertise level.

Available Tools: {', '.join(tool_names[:10])}...  # Showing first 10
Tool Categories: {', '.join(tool_categories)}

For each agent, create:
1. Name (realistic, professional)
2. Role/Job Title (specific to domain)
3. Personality Traits (3-4 key traits)
4. Preferred Tools (select from available tools based on expertise)
5. Working Style (methodical/efficient/creative/cautious/collaborative/independent)
6. Communication Style (direct/detailed/questioning/supportive/technical/casual)
7. Domain Knowledge (specific areas of expertise within the domain)

Ensure diversity in:
- Personality combinations
- Tool preferences
- Working styles
- Communication approaches

Expertise Level Guidelines:
- Novice: Limited tool knowledge, prefers simple workflows
- Intermediate: Comfortable with multiple tools, balanced approach
- Expert: Advanced tool usage, complex problem-solving abilities

Return as JSON array with complete agent specifications."""

        try:
            response = await self.model_client.create_completion(
                messages=[
                    {"role": "system", "content": "You are an expert in creating diverse, realistic agent personas for AI training."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.8,  # Higher creativity for diverse personas
                max_tokens=3000
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Parse JSON response
            import re
            json_match = re.search(r'\[.*\]', response_text, re.DOTALL)
            if json_match:
                agents_data = json.loads(json_match.group())
                
                # Convert to AgentPersona objects
                agents = []
                for agent_data in agents_data:
                    agent = AgentPersona(
                        name=agent_data.get('name', ''),
                        role=agent_data.get('role', ''),
                        expertise_level=expertise,
                        personality_traits=agent_data.get('personality_traits', []),
                        preferred_tools=agent_data.get('preferred_tools', []),
                        working_style=agent_data.get('working_style', 'methodical'),
                        communication_style=agent_data.get('communication_style', 'direct'),
                        domain_knowledge=agent_data.get('domain_knowledge', {})
                    )
                    agents.append(agent)
                
                return agents[:count]
            else:
                self.logger.error("Failed to parse JSON from agent generation response")
                return []
                
        except Exception as e:
            self.logger.error(f"Agent generation failed: {e}")
            return []
    
    async def _generate_cross_domain_agents(self, tool_specs: List[ToolSpec],
                                          domains: List[str], count: int) -> List[AgentPersona]:
        """Generate agents that work across multiple domains"""
        
        agents = []
        
        # Create combinations of domains
        domain_combinations = []
        for i in range(len(domains)):
            for j in range(i + 1, len(domains)):
                domain_combinations.append((domains[i], domains[j]))
        
        agents_per_combo = max(1, count // len(domain_combinations))
        
        for domain1, domain2 in domain_combinations[:count]:
            prompt = f"""Create a cross-domain agent that works in both {domain1} and {domain2}.

This agent should:
1. Have expertise bridging both domains
2. Understand tools from both areas
3. Solve problems requiring cross-domain thinking
4. Have a unique perspective from the intersection

Provide complete agent specification including name, role, expertise, tools, and working style."""

            try:
                response = await self.model_client.create_completion(
                    messages=[
                        {"role": "system", "content": "You are designing versatile agents that excel at cross-domain work."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.8,
                    max_tokens=1000
                )
                
                # Simplified parsing for cross-domain agents
                agent = AgentPersona(
                    name=f"Cross-Domain {domain1.title()}-{domain2.title()} Specialist",
                    role=f"{domain1.title()}/{domain2.title()} Integration Expert",
                    expertise_level="expert",
                    personality_traits=["versatile", "analytical", "innovative"],
                    preferred_tools=[],  # Would be filled based on response parsing
                    working_style="collaborative",
                    communication_style="detailed",
                    domain_knowledge={domain1: "advanced", domain2: "advanced"}
                )
                
                agents.append(agent)
                
            except Exception as e:
                self.logger.error(f"Cross-domain agent generation failed: {e}")
        
        return agents[:count]
    
    async def _generate_domain_tasks(self, domain: str, tool_specs: List[ToolSpec],
                                   agents: List[AgentPersona], complexity: str,
                                   count: int) -> List[TaskSpec]:
        """Generate tasks for a specific domain and complexity"""
        
        domain_tools = [tool for tool in tool_specs if domain.replace('_', ' ') in tool.description.lower()]
        domain_agents = [agent for agent in agents if domain in str(agent.domain_knowledge)]
        
        prompt = f"""Generate {count} realistic tasks for the {domain} domain with {complexity} complexity.

Available Tools: {[tool.name for tool in domain_tools[:15]]}
Agent Types: {[agent.role for agent in domain_agents[:5]]}

Task Requirements:
1. Realistic scenarios that professionals in this domain actually face
2. Appropriate complexity level ({complexity})
3. Clear success criteria and evaluation metrics
4. Specify required and optional tools
5. Include context requirements and constraints

Complexity Guidelines:
- Simple: Single tool, straightforward objective, clear path to solution
- Medium: Multiple tools, some ambiguity, requires planning
- Complex: Many tools, ambiguous requirements, multi-step process, error handling

For each task, provide:
1. Title (descriptive, professional)
2. Description (detailed scenario with context)
3. Required Tools (minimum tools needed)
4. Optional Tools (tools that could help but aren't essential)
5. Success Criteria (specific, measurable outcomes)
6. Evaluation Metrics (how to assess quality)
7. Time Constraints (if applicable)
8. Context Requirements (domain knowledge, data access, etc.)

Return as JSON array of task specifications."""

        try:
            response = await self.model_client.create_completion(
                messages=[
                    {"role": "system", "content": "You are an expert task designer creating realistic, challenging scenarios for AI training."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=4000
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Parse JSON response
            import re
            json_match = re.search(r'\[.*\]', response_text, re.DOTALL)
            if json_match:
                tasks_data = json.loads(json_match.group())
                
                # Convert to TaskSpec objects
                tasks = []
                for i, task_data in enumerate(tasks_data):
                    task = TaskSpec(
                        id=f"{domain}_{complexity}_{i}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                        title=task_data.get('title', ''),
                        description=task_data.get('description', ''),
                        complexity=complexity,
                        domain=domain,
                        required_tools=task_data.get('required_tools', []),
                        optional_tools=task_data.get('optional_tools', []),
                        success_criteria=task_data.get('success_criteria', []),
                        evaluation_metrics=task_data.get('evaluation_metrics', {}),
                        time_constraints=task_data.get('time_constraints'),
                        context_requirements=task_data.get('context_requirements', [])
                    )
                    tasks.append(task)
                
                return tasks[:count]
            else:
                self.logger.error("Failed to parse JSON from task generation response")
                return []
                
        except Exception as e:
            self.logger.error(f"Task generation failed: {e}")
            return []
    
    async def _generate_cross_domain_tasks(self, tool_specs: List[ToolSpec],
                                         agents: List[AgentPersona], domains: List[str],
                                         count: int) -> List[TaskSpec]:
        """Generate tasks that span multiple domains"""
        
        tasks = []
        
        # Create domain combinations for cross-domain tasks
        domain_combinations = []
        for i in range(len(domains)):
            for j in range(i + 1, len(domains)):
                domain_combinations.append((domains[i], domains[j]))
        
        tasks_per_combo = max(1, count // len(domain_combinations))
        
        for domain1, domain2 in domain_combinations[:count]:
            domain1_tools = [tool for tool in tool_specs if domain1.replace('_', ' ') in tool.description.lower()]
            domain2_tools = [tool for tool in tool_specs if domain2.replace('_', ' ') in tool.description.lower()]
            
            prompt = f"""Create a complex task that requires expertise from both {domain1} and {domain2} domains.

Domain 1 Tools: {[tool.name for tool in domain1_tools[:8]]}
Domain 2 Tools: {[tool.name for tool in domain2_tools[:8]]}

The task should:
1. Require tools and knowledge from both domains
2. Present a realistic business or research scenario
3. Have clear deliverables and success criteria
4. Include potential challenges and decision points

Provide complete task specification with title, description, required tools, success criteria, and evaluation metrics."""

            try:
                response = await self.model_client.create_completion(
                    messages=[
                        {"role": "system", "content": "You are designing complex, cross-domain tasks that require integration of multiple skill sets."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.7,
                    max_tokens=2000
                )
                
                # Simplified task creation for cross-domain
                task = TaskSpec(
                    id=f"cross_domain_{domain1}_{domain2}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    title=f"Cross-Domain {domain1.title()}-{domain2.title()} Integration",
                    description=f"Complex task requiring integration of {domain1} and {domain2}",
                    complexity="complex",
                    domain=f"{domain1}+{domain2}",
                    required_tools=[tool.name for tool in domain1_tools[:3]] + [tool.name for tool in domain2_tools[:3]],
                    optional_tools=[],
                    success_criteria=["Cross-domain integration achieved", "Both domain requirements met"],
                    evaluation_metrics={"integration_quality": "high", "domain_coverage": "complete"},
                    time_constraints=None,
                    context_requirements=["Cross-domain expertise", "Integration planning"]
                )
                
                tasks.append(task)
                
            except Exception as e:
                self.logger.error(f"Cross-domain task generation failed: {e}")
        
        return tasks[:count]
    
    async def _find_compatible_agents(self, task: TaskSpec, 
                                    agents: List[AgentPersona]) -> List[Tuple[AgentPersona, float]]:
        """Find agents compatible with a specific task"""
        
        compatible_agents = []
        
        for agent in agents:
            compatibility_score = self._calculate_compatibility(agent, task)
            if compatibility_score > 0.3:  # Minimum compatibility threshold
                compatible_agents.append((agent, compatibility_score))
        
        # Sort by compatibility score
        compatible_agents.sort(key=lambda x: x[1], reverse=True)
        
        return compatible_agents
    
    def _calculate_compatibility(self, agent: AgentPersona, task: TaskSpec) -> float:
        """Calculate compatibility score between agent and task"""
        
        score = 0.0
        
        # Domain match
        if task.domain in agent.domain_knowledge:
            score += 0.4
        
        # Tool familiarity
        agent_tools = set(agent.preferred_tools)
        required_tools = set(task.required_tools)
        optional_tools = set(task.optional_tools)
        
        if agent_tools.intersection(required_tools):
            score += 0.3
        
        if agent_tools.intersection(optional_tools):
            score += 0.1
        
        # Expertise level vs task complexity
        expertise_complexity_match = {
            ('novice', 'simple'): 0.2,
            ('novice', 'medium'): 0.1,
            ('novice', 'complex'): 0.05,
            ('intermediate', 'simple'): 0.15,
            ('intermediate', 'medium'): 0.2,
            ('intermediate', 'complex'): 0.15,
            ('expert', 'simple'): 0.1,
            ('expert', 'medium'): 0.15,
            ('expert', 'complex'): 0.2
        }
        
        score += expertise_complexity_match.get((agent.expertise_level, task.complexity), 0)
        
        return min(score, 1.0)  # Cap at 1.0
    
    async def _create_agent_task_pair(self, agent: AgentPersona, task: TaskSpec,
                                    compatibility_score: float) -> AgentTaskPair:
        """Create an agent-task pair with detailed analysis"""
        
        # Identify expected challenges
        challenges = []
        if compatibility_score < 0.7:
            challenges.append("Tool unfamiliarity")
        if agent.expertise_level == 'novice' and task.complexity == 'complex':
            challenges.append("Complexity mismatch")
        if task.domain not in agent.domain_knowledge:
            challenges.append("Domain knowledge gap")
        
        # Define learning objectives
        learning_objectives = []
        if agent.expertise_level == 'novice':
            learning_objectives.append("Basic tool usage")
        if task.complexity == 'complex':
            learning_objectives.append("Multi-step problem solving")
        if len(task.required_tools) > 3:
            learning_objectives.append("Tool coordination")
        
        return AgentTaskPair(
            agent=agent,
            task=task,
            compatibility_score=compatibility_score,
            expected_challenges=challenges,
            learning_objectives=learning_objectives
        )
    
    def save_agents_and_tasks(self, agents: List[AgentPersona], tasks: List[TaskSpec],
                            pairs: List[AgentTaskPair], output_dir: str):
        """Save generated agents, tasks, and pairs to files"""
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save agents
        agents_data = []
        for agent in agents:
            agents_data.append({
                'name': agent.name,
                'role': agent.role,
                'expertise_level': agent.expertise_level,
                'personality_traits': agent.personality_traits,
                'preferred_tools': agent.preferred_tools,
                'working_style': agent.working_style,
                'communication_style': agent.communication_style,
                'domain_knowledge': agent.domain_knowledge
            })
        
        with open(os.path.join(output_dir, 'agents.json'), 'w', encoding='utf-8') as f:
            json.dump(agents_data, f, ensure_ascii=False, indent=2)
        
        # Save tasks
        tasks_data = []
        for task in tasks:
            tasks_data.append({
                'id': task.id,
                'title': task.title,
                'description': task.description,
                'complexity': task.complexity,
                'domain': task.domain,
                'required_tools': task.required_tools,
                'optional_tools': task.optional_tools,
                'success_criteria': task.success_criteria,
                'evaluation_metrics': task.evaluation_metrics,
                'time_constraints': task.time_constraints,
                'context_requirements': task.context_requirements
            })
        
        with open(os.path.join(output_dir, 'tasks.json'), 'w', encoding='utf-8') as f:
            json.dump(tasks_data, f, ensure_ascii=False, indent=2)
        
        # Save pairs
        pairs_data = []
        for pair in pairs:
            pairs_data.append({
                'agent_name': pair.agent.name,
                'task_id': pair.task.id,
                'compatibility_score': pair.compatibility_score,
                'expected_challenges': pair.expected_challenges,
                'learning_objectives': pair.learning_objectives
            })
        
        with open(os.path.join(output_dir, 'agent_task_pairs.json'), 'w', encoding='utf-8') as f:
            json.dump(pairs_data, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"Saved {len(agents)} agents, {len(tasks)} tasks, and {len(pairs)} pairs to {output_dir}")


async def main():
    """Test the agent task generator"""
    from core.tool_spec_generator import ToolSpecGenerator
    
    # First generate some tools
    tool_generator = ToolSpecGenerator()
    tool_specs = await tool_generator.generate_tool_specifications(
        domains=['data_analysis', 'software_development'], 
        count=20
    )
    
    # Then generate agents and tasks
    agent_task_generator = AgentTaskGenerator()
    
    domains = ['data_analysis', 'software_development']
    
    # Generate agents
    agents = await agent_task_generator.generate_agents(tool_specs, domains, count=10)
    print(f"Generated {len(agents)} agents")
    
    # Generate tasks  
    tasks = await agent_task_generator.generate_tasks(tool_specs, agents, domains, count=15)
    print(f"Generated {len(tasks)} tasks")
    
    # Create agent-task pairs
    pairs = await agent_task_generator.create_agent_task_pairs(agents, tasks)
    print(f"Created {len(pairs)} agent-task pairs")
    
    # Save results
    agent_task_generator.save_agents_and_tasks(agents, tasks, pairs, 'data/generated')


if __name__ == "__main__":
    asyncio.run(main())