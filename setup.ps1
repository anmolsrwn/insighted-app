# InsightEd Setup Script (PowerShell version)
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  InsightEd Setup" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Step 1: Install dependencies
Write-Host "`n[1/3] Installing Python dependencies..." -ForegroundColor Yellow
python -m pip install "streamlit>=1.32.0" "streamlit-authenticator>=0.3.3" pandas numpy "scikit-learn>=1.4.0" "imbalanced-learn>=0.12.0" "shap>=0.45.0" matplotlib fpdf2 ucimlrepo PyYAML bcrypt altair
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: pip install failed." -ForegroundColor Red; exit 1 }

# Step 2: Generate auth config
Write-Host "`n[2/3] Generating auth config..." -ForegroundColor Yellow
python generate_auth_config.py
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: auth config failed." -ForegroundColor Red; exit 1 }

# Step 3: Train model
Write-Host "`n[3/3] Training model on UCI dataset..." -ForegroundColor Yellow
python model/train_model.py
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: model training failed." -ForegroundColor Red; exit 1 }

Write-Host "`n============================================================" -ForegroundColor Green
Write-Host "  Setup complete! Launch with:" -ForegroundColor Green
Write-Host "  streamlit run app.py" -ForegroundColor White
Write-Host "`n  Demo credentials:" -ForegroundColor Green
Write-Host "  admin     / admin123" -ForegroundColor White
Write-Host "  counselor / counselor123" -ForegroundColor White
Write-Host "============================================================" -ForegroundColor Green
