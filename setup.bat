@echo off
echo ============================================================
echo  InsightEd Setup Script
echo  This installs all dependencies, generates auth config,
echo  and trains the model on the UCI dataset.
echo ============================================================
echo.

echo [1/3] Installing Python dependencies...
python -m pip install "streamlit>=1.32.0" "streamlit-authenticator>=0.3.3" pandas numpy "scikit-learn>=1.4.0" "imbalanced-learn>=0.12.0" "shap>=0.45.0" matplotlib fpdf2 ucimlrepo PyYAML bcrypt altair
if %errorlevel% neq 0 (
    echo ERROR: pip install failed. Make sure Python is in your PATH.
    pause
    exit /b 1
)
echo.

echo [2/3] Generating auth config with hashed passwords...
python generate_auth_config.py
if %errorlevel% neq 0 (
    echo ERROR: auth config generation failed.
    pause
    exit /b 1
)
echo.

echo [3/3] Training the Random Forest model on UCI dataset...
echo       (This will download the dataset if not already cached)
python model/train_model.py
if %errorlevel% neq 0 (
    echo ERROR: Model training failed.
    pause
    exit /b 1
)
echo.

echo ============================================================
echo  Setup complete! To launch InsightEd:
echo    streamlit run app.py
echo.
echo  Demo credentials:
echo    admin     / admin123
echo    counselor / counselor123
echo ============================================================
pause
