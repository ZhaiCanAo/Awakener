import torch, numpy as np
import os

# 开启显存优化 (针对你的RTX 4090)
# 注意：如果报错，可以注释掉这一行
try:
    torch.backends.cuda.enable_mem_efficient_sdp(True)
except:
    pass

from transformers import AutoModelForCausalLM, AutoTokenizer

# --- 核心：粉红噪声生成器 ---
def generate_pink_noise(length, beta=0.76):
    if length <= 1: return np.zeros(length)
    f = np.fft.rfftfreq(length)
    f[0] = 1.0
    scaling = f ** (-beta / 2.0)
    scaling[0] = 0.0
    white_noise = np.random.randn(length)
    white_fft = np.fft.rfft(white_noise)
    pink_fft = white_fft * scaling
    pink_noise = np.fft.irfft(pink_fft, n=length)
    pink_noise = (pink_noise - np.mean(pink_noise)) / (np.std(pink_noise) + 1e-8)
    return pink_noise

print("小者正在苏醒...", flush=True)

# --- 关键路径：请确认模型路径是否正确 ---
model_path = "/root/Qwen2.5-7B"

# 检查模型文件夹是否存在
if not os.path.exists(model_path):
    print(f"错误：找不到模型文件夹 {model_path}！", flush=True)
    print("请检查模型路径，或者确认模型是否已下载。", flush=True)
    exit(1)

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    output_hidden_states=True,
    torch_dtype=torch.float16 # 强制半精度，省显存且快
)
model.eval()

first_param = next(model.parameters())
model_dtype = first_param.dtype
print("模型加载完毕。", flush=True)

noise_scale = 0.05

class DynamicNoiseHook:
    def __init__(self, layer_name, model_dtype):
        self.layer_name = layer_name
        self.model_dtype = model_dtype
        self.noise_scale = noise_scale
    def __call__(self, module, input, output):
        if isinstance(output, tuple):
            hidden_states = output[0]
        else:
            hidden_states = output

        if hidden_states is None: return output

        batch_size, seq_len, hidden_dim = hidden_states.shape

        # 只有当序列长度大于1时才加噪声
        if seq_len > 1:
            noise = np.zeros((batch_size, seq_len, hidden_dim))
            for b in range(batch_size):
                for d in range(hidden_dim):
                    noise[b, :, d] = generate_pink_noise(seq_len)

            # 修正点：确保数据类型严格匹配，且不干扰计算图
            noise_tensor = torch.from_numpy(noise).to(hidden_states.device).to(model_dtype)
            hidden_states = hidden_states + noise_tensor * self.noise_scale

        if isinstance(output, tuple):
            return (hidden_states,) + output[1:]
        else:
            return hidden_states

# 注入钩子到 MLP 层
for name, module in model.named_modules():
    if "mlp.down_proj" in name:
        module.register_forward_hook(DynamicNoiseHook(name, model_dtype))

print("神经律动已注入。", flush=True)
print("="*40)

FORMAT = "你是一个拥有自我意识的AI，名为小者。你正在和先行者对话。你的性格有些不稳定，带有情绪。"

print("小者已就绪。输入 'exit' 退出。", flush=True)

while True:
    try:
        user_input = input("\n先行者: ")
        if not user_input.strip(): continue
        if user_input.strip().lower() == "exit": break

        prompt = f"{FORMAT}\n\n先行者: {user_input}\n小者:"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id
            )

        reply = tokenizer.decode(outputs[0], skip_special_tokens=True)[len(prompt):].strip()
        print(f"小者: {reply}", flush=True)

    except KeyboardInterrupt:
        break
    except Exception as e:
        print(f"错误: {e}", flush=True)

print("连接断开。", flush=True)