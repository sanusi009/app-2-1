# import needed libraries
import diffusers
import torch
import gc
import streamlit as st

# Set the device and `dtype` for GPUs
if torch.cuda.is_available():
    device = "cuda"
    dtype = torch.float16
    # Clear GPU memory only if CUDA is available
    torch.cuda.empty_cache()
    gc.collect()
    # Check available memory
    print(f"GPU memory allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
    print(f"GPU memory reserved: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")
else:
    device = "cpu"
    dtype = torch.float32
    print("CUDA not available, using CPU")

# The dictionary mapping style names to style strings
style_dict = {
    "none": "",
    "anime": "cartoon, animated, Studio Ghibli style, cute, Japanese animation",
    # A photograph on film suggests an artistic approach
    "photo": "photograph, film, 35 mm camera",
    "video game": "rendered in unreal engine, hyper-realistic, volumetric lighting, --ar 9:16 --hd --q 2",
    "watercolor": "painting, watercolors, pastel, composition",
}

# Load Stable Diffusion (load_model function)
@st.cache_resource
def load_model():
    # Clear memory before loading
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
    
    pipeline = diffusers.AutoPipelineForText2Image.from_pretrained(
        "CompVis/stable-diffusion-v1-4",
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True
    )
    pipeline.to(device)
    
    # Enable memory optimizations if using CUDA
    if torch.cuda.is_available():
        pipeline.enable_attention_slicing()
        pipeline.enable_vae_slicing()
    
    return pipeline

# The generate_images function
def generate_images(prompt, pipeline, n, guidance=7.5, steps=50, style="none"):
    style_text = style_dict[style]
    full_prompt = prompt + " " + style_text if style_text else prompt
    output = pipeline(
        [full_prompt] * n, 
        guidance_scale=guidance, 
        num_inference_steps=steps
    )
    return output.images

# The main function
def main():
    st.title("Stable Diffusion GUI")
    
    num_images = st.sidebar.number_input("Number of Images", min_value=1, max_value=10, value=1)
    prompt = st.sidebar.text_area("Text-to-Image Prompt")
    guidance_help = "Lower values follow the prompt less strictly. Higher values risk distorted images."
    guidance = st.sidebar.slider("Guidance", 2.0, 15.0, 7.5, help=guidance_help)
    steps_help = "More steps produces better images but takes longer."
    steps = st.sidebar.slider("Steps", 10, 150, 50, help=steps_help)
    style = st.sidebar.selectbox("Style", options=list(style_dict.keys()))
    generate = st.sidebar.button("Generate Images")
    
    if generate:
        if not prompt:
            st.error("Please enter a prompt!")
        else:
            with st.spinner("Generating images..."):
                try:
                    pipeline = load_model()
                    images = generate_images(
                        prompt, pipeline, num_images, guidance, steps, style
                    )
                    for im in images:
                        st.image(im)
                except Exception as e:
                    st.error(f"Error generating images: {str(e)}")
                    st.info("If you're getting memory errors, try reducing the number of images or steps.")

if __name__ == "__main__":
    main()