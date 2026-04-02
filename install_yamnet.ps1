Write-Host "==========================================" -ForegroundColor Green
Write-Host "CLEAN INSTALLATION of YAMNet" -ForegroundColor Green
Write-Host "Location: $PWD" -ForegroundColor Yellow
Write-Host "==========================================" -ForegroundColor Green

# Remove old venv
Write-Host "`n1. Removing old virtual environment..." -ForegroundColor Cyan
if (Test-Path "venv") {
    Remove-Item -Recurse -Force venv
    Write-Host "   Old venv removed" -ForegroundColor Green
}

# Create new venv
Write-Host "`n2. Creating new virtual environment..." -ForegroundColor Cyan
python -m venv venv
if ($LASTEXITCODE -ne 0) {
    Write-Host "   Failed to create venv" -ForegroundColor Red
    exit 1
}

# Activate
Write-Host "`n3. Activating virtual environment..." -ForegroundColor Cyan
.\venv\Scripts\Activate.ps1

# Upgrade pip
Write-Host "`n4. Upgrading pip..." -ForegroundColor Cyan
python -m pip install --upgrade pip

# Install TensorFlow dependencies first
Write-Host "`n5. Installing TensorFlow dependencies..." -ForegroundColor Cyan
pip install protobuf==3.20.3
pip install ml-dtypes==0.3.1
pip install tensorboard==2.16.2

# Install TensorFlow
Write-Host "`n6. Installing TensorFlow 2.16.1..." -ForegroundColor Cyan
pip install tensorflow==2.16.1
if ($LASTEXITCODE -ne 0) {
    Write-Host "   TensorFlow installation failed" -ForegroundColor Red
    exit 1
}

# Install other packages
Write-Host "`n7. Installing other packages..." -ForegroundColor Cyan
pip install tensorflow-hub==0.16.1
pip install numpy==1.26.4
pip install scipy==1.13.0
pip install librosa==0.10.1
pip install pydub==0.25.1  # Alternative to soundfile
pip install flask==3.0.0 flask-cors==4.0.0
pip install psutil==5.9.6

Write-Host "`n==========================================" -ForegroundColor Green
Write-Host "INSTALLATION COMPLETE!" -ForegroundColor Green
Write-Host "==========================================" -ForegroundColor Green

Write-Host "`nTo run YAMNet:" -ForegroundColor Yellow
Write-Host "1. Activate: .\venv\Scripts\Activate.ps1" -ForegroundColor White
Write-Host "2. Run: python yamnet_working.py" -ForegroundColor White

Write-Host "`nFiles will be created in:" -ForegroundColor Yellow
Write-Host "  $PWD" -ForegroundColor White

Write-Host "`nPress any key to continue..." -ForegroundColor Gray
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
