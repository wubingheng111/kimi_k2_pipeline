"""
统一的模型客户端
支持多种 AI 服务提供商
"""

import os
import yaml
from typing import Dict, Any, Optional
import openai

# 尝试加载 .env 文件中的环境变量
try:
    from dotenv import load_dotenv
    load_dotenv()  # 自动查找并加载 .env 文件
    print("✅ 已加载 .env 文件中的环境变量")
except ImportError:
    print("💡 提示：安装 python-dotenv 可支持 .env 文件: pip install python-dotenv")
except Exception as e:
    print(f"⚠️ 加载 .env 文件失败: {e}")


class ModelClient:
    """
    统一的模型客户端
    支持多种AI服务提供商，包括月之暗面、OpenAI、阿里云等
    """
    
    def __init__(self, config_path: str = "config/model_providers.yaml"):
        self.providers_config = self._load_providers_config(config_path)
        self.current_provider = self.providers_config.get('current_provider', 'moonshot')
        self.client = self._initialize_client()
    
    def _load_providers_config(self, config_path: str) -> Dict[str, Any]:
        """加载提供商配置"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                # 处理空文件或无效YAML的情况
                if config is None:
                    print("⚠️ 配置文件为空，使用默认配置")
                    return self._get_default_config()
                return config
        except FileNotFoundError:
            print("⚠️ 配置文件不存在，使用默认配置")
            return self._get_default_config()
        except Exception as e:
            print(f"⚠️ 配置文件读取失败: {e}，使用默认配置")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """获取默认配置"""
        return {
            'current_provider': 'groq',
            'providers': {
                'groq': {
                    'base_url': 'https://api.groq.com/openai/v1',
                    'model': 'llama-3.1-8b-instant',
                    'api_key_env': 'GROQ_API_KEY',
                    'description': 'Groq 超快推理',
                    'pricing': '免费额度大'
                },
                'moonshot': {
                    'base_url': 'https://api.moonshot.cn/v1',
                    'model': 'moonshot-v1-8k',
                    'api_key_env': 'MOONSHOT_API_KEY',
                    'description': '月之暗面 Kimi API',
                    'pricing': '相对便宜'
                },
                'ollama': {
                    'base_url': 'http://localhost:11434/v1',
                    'model': 'qwen2.5:7b',
                    'api_key_env': 'OLLAMA_API_KEY',
                    'description': '本地 Ollama 服务',
                    'pricing': '完全免费',
                    'local': True
                }
            },
            'api_key_guides': {
                'groq': 'https://groq.com/ - 免费注册，额度很大',
                'moonshot': 'https://platform.moonshot.cn/ - 注册并获取 API Key',
                'ollama': '本地安装：curl -fsSL https://ollama.ai/install.sh | sh'
            }
        }
    
    def _initialize_client(self) -> openai.AsyncOpenAI:
        """初始化客户端"""
        provider_config = self.providers_config['providers'][self.current_provider]
        
        # 获取API密钥
        api_key_env = provider_config.get('api_key_env', 'OPENAI_API_KEY')
        api_key = os.getenv(api_key_env)
        
        if not api_key and not provider_config.get('local', False):
            # 检查是否有硬编码的API key（兼容性处理）
            if api_key_env.startswith('sk-'):
                print(f"⚠️ 检测到直接配置的API密钥，将使用该密钥")
                api_key = api_key_env
            else:
                available_providers = self._get_available_providers()
                if available_providers:
                    print(f"⚠️ 未找到 {api_key_env}，自动切换到可用的提供商...")
                    self.current_provider = available_providers[0]
                    return self._initialize_client()
                else:
                    raise ValueError(f"""
❌ 未找到API密钥: {api_key_env}

📖 获取方法:
{self._get_api_key_guide()}

💡 或者您可以使用其他提供商:
{self._list_providers()}
""")
        
        # 创建客户端
        client_kwargs = {
            'api_key': api_key or 'not-needed',  # 本地服务可能不需要key
            'base_url': provider_config.get('base_url')
        }
        
        # 特殊处理某些提供商
        if self.current_provider == 'azure_openai':
            # Azure需要特殊配置
            client_kwargs['azure_endpoint'] = provider_config.get('base_url')
            client_kwargs['api_version'] = "2024-02-15-preview"
        
        return openai.AsyncOpenAI(**client_kwargs)
    
    def _get_available_providers(self) -> list:
        """获取可用的提供商列表"""
        available = []
        for provider_name, config in self.providers_config['providers'].items():
            api_key_env = config.get('api_key_env')
            # 检查本地服务、环境变量或直接配置的密钥
            if (config.get('local', False) or 
                os.getenv(api_key_env) or 
                (api_key_env and api_key_env.startswith('sk-'))):
                available.append(provider_name)
        
        # 优先保持moonshot在列表前面（如果可用）
        if 'moonshot' in available:
            available.remove('moonshot')
            available.insert(0, 'moonshot')
        
        return available
    
    def _get_api_key_guide(self) -> str:
        """获取当前提供商的API密钥获取指南"""
        guides = self.providers_config.get('api_key_guides', {})
        return guides.get(self.current_provider, "请查看提供商官网获取API密钥")
    
    def _list_providers(self) -> str:
        """列出所有可用提供商"""
        providers = []
        for name, config in self.providers_config['providers'].items():
            desc = config.get('description', name)
            pricing = config.get('pricing', '未知')
            providers.append(f"  • {name}: {desc} ({pricing})")
        return "\n".join(providers)
    
    def get_model_name(self) -> str:
        """获取当前使用的模型名称"""
        return self.providers_config['providers'][self.current_provider]['model']
    
    def get_provider_info(self) -> Dict[str, Any]:
        """获取当前提供商信息"""
        config = self.providers_config['providers'][self.current_provider]
        return {
            'provider': self.current_provider,
            'model': config['model'],
            'description': config.get('description', ''),
            'pricing': config.get('pricing', ''),
            'base_url': config.get('base_url', '')
        }
    
    async def create_completion(self, messages: list, **kwargs) -> Any:
        """创建聊天完成"""
        return await self._create_completion_with_retry(messages, max_retries=3, **kwargs)
    
    async def _create_completion_with_retry(self, messages: list, max_retries: int = 3, **kwargs) -> Any:
        """带重试的创建聊天完成"""
        import asyncio
        
        model = self.get_model_name()
        
        # 设置默认参数
        default_params = {
            'model': model,
            'messages': messages,
            'temperature': 0.7,
            'max_tokens': 2048
        }
        default_params.update(kwargs)
        
        for retry_count in range(max_retries):
            try:
                # 仅对moonshot添加预防性延迟
                if self.current_provider == 'moonshot':
                    # Moonshot API限制严格，预防性等待
                    await asyncio.sleep(22)  # 稍微减少等待时间
                
                return await self.client.chat.completions.create(**default_params)
            except Exception as e:
                error_str = str(e)
                
                # 处理速率限制错误
                if "rate_limit" in error_str.lower() or "429" in error_str:
                    print(f"⚠️ {self.current_provider} 遇到速率限制，等待后重试...")
                    if self.current_provider == 'moonshot':
                        await asyncio.sleep(35)  # moonshot需要更长等待时间
                    else:
                        await asyncio.sleep(15)  # 其他提供商等待15秒
                    
                    if retry_count < max_retries - 1:
                        continue
                
                # 处理网络连接错误
                if any(network_error in error_str.lower() for network_error in [
                    'ssl', 'connection', 'timeout', 'network', 'cancellederror'
                ]):
                    print(f"⚠️ {self.current_provider} 网络连接错误，等待后重试... (第{retry_count + 1}次)")
                    await asyncio.sleep(min(5 * (retry_count + 1), 20))  # 指数退避，最多20秒
                    
                    if retry_count < max_retries - 1:
                        continue
                
                # 其他错误直接抛出
                print(f"⚠️ {self.current_provider} 请求失败: {error_str}")
                raise e
    
    def switch_provider(self, provider_name: str) -> bool:
        """手动切换提供商"""
        if provider_name not in self.providers_config['providers']:
            print(f"❌ 未知提供商: {provider_name}")
            print(f"可用提供商: {list(self.providers_config['providers'].keys())}")
            return False
        
        try:
            self.current_provider = provider_name
            self.client = self._initialize_client()
            print(f"✅ 已切换到: {provider_name}")
            return True
        except Exception as e:
            print(f"❌ 切换失败: {e}")
            return False
    
    def test_connection(self) -> bool:
        """测试连接"""
        import asyncio
        
        async def _test():
            try:
                response = await self.create_completion(
                    messages=[{"role": "user", "content": "你好"}],
                    max_tokens=10
                )
                return True
            except Exception as e:
                print(f"连接测试失败: {e}")
                return False
        
        return asyncio.run(_test())


def get_recommended_setup() -> str:
    """获取推荐的设置指南"""
    return """
🚀 推荐设置指南

💰 免费/便宜选项:
1. Moonshot (月之暗面) - 原生 Kimi 技术支持
   export MOONSHOT_API_KEY="your-key"
   
2. Groq - 免费额度大，速度快
   export GROQ_API_KEY="your-key"
   
3. 本地 Ollama - 完全免费
   curl -fsSL https://ollama.ai/install.sh | sh
   ollama pull qwen2.5:7b

🏢 企业选项:
1. 阿里云通义千问 - 国内访问稳定
   export DASHSCOPE_API_KEY="your-key"
   
2. Azure OpenAI - 企业级服务
   export AZURE_OPENAI_API_KEY="your-key"

💡 使用方法:
选择任意一个提供商，设置对应的环境变量即可！
""" 