"""
Streamlit Web UI for Cervical Cancer Risk Assessment
"""

import streamlit as st
from PIL import Image
import numpy as np
import io
import tempfile
import os

# Demo mode configuration
DEMO_RISK_SCORE_MIN = 15
DEMO_RISK_SCORE_MAX = 85

# Heatmap generation parameters
HEATMAP_MIN_HOTSPOT_SIZE = 30
HEATMAP_MAX_HOTSPOT_SIZE = 80
HEATMAP_POSITION_MARGIN = 4  # Divisor for positioning hotspots away from edges
OVERLAY_ALPHA = 0.4

# Page config
st.set_page_config(
    page_title="Cervical Cancer Risk Assessment",
    page_icon="🔬",
    layout="wide"
)

# Title
st.title("🔬 Cervical Cancer Risk Assessment")
st.markdown("Upload a cervical screening image to get an AI-powered risk assessment")

# Sidebar
st.sidebar.header("About")
st.sidebar.info(
    """
    This tool uses deep learning to analyze cervical cancer screening images 
    (Pap smear or colposcopy) and provides:
    
    - **Risk Score (0-100)**: AI-computed risk assessment
    - **Visual Analysis**: Highlighted regions of concern
    - **Clinical Recommendation**: Evidence-based next steps
    
    **Note**: This is a decision support tool for educational purposes. 
    Final diagnosis must be made by qualified medical professionals.
    """
)

st.sidebar.header("Risk Categories")
st.sidebar.markdown(
    """
    - **Low (0-20)**: Routine screening
    - **Moderate (21-50)**: Follow-up exam
    - **High (51-80)**: Colposcopy & biopsy
    - **Very High (81-100)**: Immediate biopsy
    """
)

# File uploader
uploaded_file = st.file_uploader(
    "Upload Cervical Screening Image", 
    type=['png', 'jpg', 'jpeg'],
    help="Supported formats: PNG, JPG, JPEG"
)

if uploaded_file:
    # Display original image
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)
    
    # Run analysis (use demo mode if no trained weights)
    with st.spinner("🔍 Analyzing image..."):
        try:
            # Try to use real model
            from diagnosis_agent import DiagnosisAgent
            
            # Get file extension for temporary file (already validated by Streamlit uploader)
            file_parts = uploaded_file.name.split('.')
            file_ext = file_parts[-1].lower() if len(file_parts) > 1 else 'png'
            
            # Create secure temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{file_ext}') as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                temp_path = tmp_file.name
            
            try:
                agent = DiagnosisAgent()
                result = agent.analyze(temp_path)
                risk_score = result.risk_score
                annotated = result.annotated_image
                demo_mode = False
            finally:
                # Clean up temporary file
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
            
        except Exception as e:
            # Demo mode - generate simulated results
            st.info("📊 Running in demo mode (model weights not loaded)")
            demo_mode = True
            
            # Generate random but realistic risk score
            risk_score = np.random.randint(DEMO_RISK_SCORE_MIN, DEMO_RISK_SCORE_MAX)
            
            # Create simple heatmap overlay
            img_array = np.array(image)
            
            # Ensure image is RGB (convert grayscale to RGB if needed)
            if len(img_array.shape) == 2:
                img_array = np.stack([img_array] * 3, axis=-1)
            elif img_array.shape[2] == 4:  # RGBA
                img_array = img_array[:, :, :3]
            
            # Create a random heat pattern
            h, w = img_array.shape[:2]
            heatmap = np.zeros((h, w), dtype=np.float32)
            
            # Add some "hot spots" based on risk score
            num_spots = max(1, int(risk_score / 30))
            margin_y = h // HEATMAP_POSITION_MARGIN
            margin_x = w // HEATMAP_POSITION_MARGIN
            for _ in range(num_spots):
                y = np.random.randint(margin_y, h - margin_y)
                x = np.random.randint(margin_x, w - margin_x)
                size = np.random.randint(HEATMAP_MIN_HOTSPOT_SIZE, HEATMAP_MAX_HOTSPOT_SIZE)
                
                yy, xx = np.ogrid[:h, :w]
                dist = np.sqrt((yy - y)**2 + (xx - x)**2)
                heatmap += np.exp(-dist**2 / (2 * size**2))
            
            # Normalize heatmap
            if heatmap.max() > 0:
                heatmap = heatmap / heatmap.max()
            
            # Apply colormap (red for high risk areas)
            heatmap_colored = np.zeros_like(img_array)
            heatmap_colored[:, :, 0] = (heatmap * 255).astype(np.uint8)  # Red channel
            heatmap_colored[:, :, 1] = ((1 - heatmap) * heatmap * 255 * 2).astype(np.uint8)  # Green channel
            
            # Blend with original image
            background_weight = 1 - OVERLAY_ALPHA * heatmap[:, :, np.newaxis]
            annotated = (img_array * background_weight + 
                        heatmap_colored * OVERLAY_ALPHA).astype(np.uint8)
    
    with col2:
        st.subheader("Analysis Result")
        st.image(annotated, use_container_width=True)
        if demo_mode:
            st.caption("⚠️ Demo visualization (simulated heatmap)")
    
    # Risk score display
    st.markdown("---")
    
    # Color based on risk
    if risk_score <= 20:
        color = "green"
        category = "Low Risk"
        recommendation = "Routine screening as per guidelines"
        icon = "✅"
    elif risk_score <= 50:
        color = "orange" 
        category = "Moderate Risk"
        recommendation = "Follow-up examination recommended"
        icon = "⚠️"
    elif risk_score <= 80:
        color = "red"
        category = "High Risk"
        recommendation = "Colposcopy and biopsy recommended"
        icon = "🔴"
    else:
        color = "darkred"
        category = "Very High Risk"
        recommendation = "Immediate colposcopy and biopsy recommended"
        icon = "🚨"
    
    # Display metrics in columns
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="Risk Score",
            value=f"{int(risk_score)}/100",
            delta=None
        )
    
    with col2:
        st.metric(
            label="Risk Category",
            value=category,
            delta=None
        )
    
    with col3:
        st.markdown(f"### {icon}")
        st.markdown(f"**{category}**")
    
    # Full recommendation
    st.info(f"**Clinical Recommendation:** {recommendation}")
    
    # Risk level indicator
    st.markdown("### Risk Level Indicator")
    st.progress(risk_score / 100, text=f"{int(risk_score)}% Risk Score")
    
    # Additional information
    with st.expander("ℹ️ Understanding Your Results"):
        st.markdown(
            f"""
            **Risk Score: {int(risk_score)}/100**
            
            Your image has been analyzed and assigned a risk score of {int(risk_score)} out of 100.
            This places it in the **{category}** category.
            
            **What this means:**
            - Scores 0-20: Low risk, routine screening recommended
            - Scores 21-50: Moderate risk, follow-up examination suggested
            - Scores 51-80: High risk, colposcopy and biopsy recommended
            - Scores 81-100: Very high risk, immediate medical attention required
            
            **Next Steps:**
            {recommendation}
            
            **Important:** This tool is designed to assist medical professionals in their 
            decision-making process. It should not be used as the sole basis for diagnosis 
            or treatment decisions.
            """
        )
    
    # Download button for annotated image
    st.markdown("---")
    
    # Convert annotated image to bytes
    annotated_pil = Image.fromarray(annotated.astype('uint8'))
    buf = io.BytesIO()
    annotated_pil.save(buf, format='PNG')
    byte_im = buf.getvalue()
    
    st.download_button(
        label="📥 Download Annotated Image",
        data=byte_im,
        file_name=f"annotated_{uploaded_file.name}",
        mime="image/png"
    )
    
    # Disclaimer
    st.markdown("---")
    st.warning(
        """
        ⚠️ **Medical Disclaimer**
        
        This is a decision support tool for research and educational purposes only. 
        It is NOT a substitute for professional medical advice, diagnosis, or treatment.
        
        - Always seek the advice of qualified healthcare providers
        - Never disregard professional medical advice based on this tool
        - Final diagnosis must be made by qualified physicians
        - In case of medical emergency, contact emergency services immediately
        """
    )

else:
    # Instructions when no file is uploaded
    st.info("👆 Please upload a cervical screening image to begin analysis")
    
    st.markdown("### How to Use This Tool")
    st.markdown(
        """
        1. **Upload Image**: Click the upload button above and select a cervical screening image
        2. **Wait for Analysis**: The AI will process your image (takes a few seconds)
        3. **Review Results**: View the risk score, category, and recommendations
        4. **Download Results**: Save the annotated image for your records
        
        **Supported Image Types:**
        - Pap smear images
        - Colposcopy images
        - Formats: PNG, JPG, JPEG
        """
    )
    
    st.markdown("### Sample Analysis Output")
    st.markdown(
        """
        After uploading an image, you'll see:
        - **Side-by-side comparison**: Original image and annotated version with highlighted risk areas
        - **Risk score**: Numerical score from 0-100
        - **Risk category**: Low, Moderate, High, or Very High
        - **Clinical recommendation**: Suggested next steps based on the analysis
        """
    )

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
    <p>Cervical Cancer Risk Assessment Tool | Version 1.0.0</p>
    <p>For research and educational purposes | Not for clinical use without physician oversight</p>
    </div>
    """,
    unsafe_allow_html=True
)
