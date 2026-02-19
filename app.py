import gradio as gr
import pickle
import numpy as np


# Load the trained model
def load_model():
    """Load the saved machine learning model"""
    try:
        with open('water_model.pkl', 'rb') as f:
            model = pickle.load(f)
        print("✓ Model loaded successfully!")
        return model
    except FileNotFoundError:
        print("Error: Model file 'water_model.pkl' not found!")
        print("   Please run 'model.py' first to train and save the model.")
        return None

# Load model at startup
model = load_model()

def predict_water_potability(ph, hardness, solids, chloramines, sulfate, 
                            conductivity, organic_carbon, trihalomethanes, turbidity):
    """
    Predict water potability based on chemical parameters
    
    Args:
        ph: pH level of water (0-14)
        hardness: Hardness in mg/L
        solids: Total dissolved solids in ppm
        chloramines: Chloramines concentration in ppm
        sulfate: Sulfate concentration in mg/L
        conductivity: Electrical conductivity in μS/cm
        organic_carbon: Organic carbon content in ppm
        trihalomethanes: Trihalomethanes concentration in μg/L
        turbidity: Turbidity in NTU
        
    Returns:
        Prediction result as a formatted string
    """
    
    if model is None:
        return "ERROR: Model not loaded. Please ensure 'water_model.pkl' exists."
    
    try:
        # Feature engineering: Create the same derived features as in training
        sulfate_hardness_ratio = sulfate / (hardness + 1e-5)
        ph_turbidity_interaction = ph * turbidity
        
        features = np.array([[
            ph, 
            hardness, 
            solids, 
            chloramines, 
            sulfate, 
            conductivity, 
            organic_carbon, 
            trihalomethanes, 
            turbidity,
            sulfate_hardness_ratio,
            ph_turbidity_interaction
        ]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]
        
        # Format the result
        if prediction == 1:
            result = f"""
            ✅ **SAFE TO DRINK**
            Confidence: {probability[1]*100:.2f}%
            """
        else:
            result = f"""
            ❌ **UNSAFE TO DRINK**
            Confidence: {probability[0]*100:.2f}%
            """
        
        return result.strip()
        
    except Exception as e:
        return f"❌ Error during prediction: {str(e)}"



interface = gr.Interface(
    fn=predict_water_potability,
    inputs=[
        gr.Slider(
            minimum=0, 
            maximum=14, 
            value=7.0,
            step=0.1,
            label="pH Level",
            info="Acidity/alkalinity of water (Recommended: 6.5-8.5)"
        ),
        gr.Slider(
            minimum=0,
            maximum=500,
            value=200.0,
            step=1,
            label="Hardness (mg/L)",
            info="Calcium and magnesium concentration (Typical: 50-300)"
        ),
        gr.Slider(
            minimum=0,
            maximum=50000,
            value=20000.0,
            step=100,
            label="Solids (ppm)",
            info="Total dissolved solids (Typical: 500-30000)"
        ),
        gr.Slider(
            minimum=0,
            maximum=15,
            value=7.0,
            step=0.1,
            label="Chloramines (ppm)",
            info="Disinfectant concentration (WHO guideline: <4 ppm)"
        ),
        gr.Slider(
            minimum=0,
            maximum=500,
            value=300.0,
            step=1,
            label="Sulfate (mg/L)",
            info="Sulfate concentration (WHO guideline: <250 mg/L)"
        ),
        gr.Slider(
            minimum=0,
            maximum=1000,
            value=400.0,
            step=1,
            label="Conductivity (μS/cm)",
            info="Electrical conductivity (Typical: 50-800)"
        ),
        gr.Slider(
            minimum=0,
            maximum=30,
            value=15.0,
            step=0.1,
            label="Organic Carbon (ppm)",
            info="Total organic carbon content (Typical: 2-20)"
        ),
        gr.Slider(
            minimum=0,
            maximum=150,
            value=60.0,
            step=1,
            label="Trihalomethanes (μg/L)",
            info="Byproducts of water chlorination (WHO guideline: <80 μg/L)"
        ),
        gr.Slider(
            minimum=0,
            maximum=10,
            value=4.0,
            step=0.1,
            label="Turbidity (NTU)",
            info="Cloudiness of water (WHO guideline: <5 NTU)"
        )
    ],
    outputs=gr.Textbox(
        label="Prediction Result",
        lines=8
    ),
    title="💧 Water Potability Prediction System",
    theme=gr.themes.Soft(),
    examples=[
        [7.0, 200.0, 20000.0, 7.0, 300.0, 400.0, 15.0, 60.0, 4.0],  # Example 1
        [6.5, 180.0, 15000.0, 5.0, 250.0, 350.0, 12.0, 50.0, 3.5],  # Example 2
        [8.5, 220.0, 25000.0, 9.0, 350.0, 450.0, 18.0, 70.0, 5.0],  # Example 3
    ],
    cache_examples=False
)


if __name__ == "__main__":   
    interface.launch(
        share=True,
    )
