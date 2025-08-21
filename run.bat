@echo off
REM Face Recognition Model Evaluation - Windows Commands

if "%1"=="" goto help
if "%1"=="help" goto help
if "%1"=="install" goto install
if "%1"=="setup" goto setup
if "%1"=="test" goto test
if "%1"=="dashboard" goto dashboard
if "%1"=="eval" goto eval
if "%1"=="comprehensive" goto comprehensive
if "%1"=="coreml" goto coreml
if "%1"=="analyze" goto analyze

if "%1"=="clean" goto clean


:help
echo 🔍 Face Recognition Model Evaluation
echo ==================================
echo.
echo Available commands:
echo   run install       - Install dependencies
echo   run setup         - Setup project (install + test)
echo   run test          - Run setup tests
echo   run dashboard     - Launch dashboard
echo   run eval          - Run quick evaluation
echo   run comprehensive - Run comprehensive evaluation
echo   run coreml        - Convert models to CoreML
echo   run analyze       - Analyze existing results

echo   run clean         - Clean outputs
echo.
echo Examples:
echo   run eval data/seeds data/gallery
echo   run analyze
echo   run coreml buffalo_l
echo   run dashboard
goto end

:install
echo 📦 Installing dependencies...
pip install -r requirements.txt
pip install -e .
echo ✅ Installation complete
goto end

:setup
call :install
call :test
echo 🎉 Project setup complete!
goto end

:test
echo 🧪 Running setup tests...
python test_setup.py
goto end

:dashboard
echo 🚀 Launching dashboard...
python dashboard.py
goto end

:eval
echo 📊 Running evaluation...
if "%2"=="" (
    echo Error: Please provide seeds and gallery paths
    echo Usage: run eval SEEDS GALLERY [--tier2]
    goto end
)
if "%3"=="" (
    echo Error: Please provide gallery path
    echo Usage: run eval SEEDS GALLERY [--tier2]
    goto end
)
if "%4"=="--tier2" (
    python main.py --seeds %2 --gallery %3 --tier2
) else (
    python main.py --seeds %2 --gallery %3
)
goto end

:comprehensive
echo 📊 Running comprehensive evaluation...
if "%2"=="" (
    echo Error: Please provide seeds and gallery paths
    echo Usage: run comprehensive SEEDS GALLERY
    goto end
)
if "%3"=="" (
    echo Error: Please provide gallery path
    echo Usage: run comprehensive SEEDS GALLERY
    goto end
)
python scripts/comprehensive_evaluation.py --seeds %2 --gallery %3
goto end

:coreml
echo 📱 Converting models to ONNX and CoreML...
if "%2"=="all" (
    python scripts/convert_to_coreml.py --all
) else if "%2"=="" (
    python scripts/convert_to_coreml.py --all
) else (
    python scripts/convert_to_coreml.py --model %2
)
goto end

:analyze
echo 📊 Analyzing existing results...
python scripts\analyze_results.py
goto end



:clean
echo 🧹 Cleaning outputs...
if exist outputs rmdir /s /q outputs
if exist __pycache__ rmdir /s /q __pycache__
if exist src\**\__pycache__ rmdir /s /q src\**\__pycache__
echo ✅ Cleanup complete
goto end

:end
