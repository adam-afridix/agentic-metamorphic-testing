# Start the drive-local Linux environment in the default WSL2 distribution.
$ErrorActionPreference = 'Stop'
& wsl.exe --cd $PSScriptRoot --exec bash scripts/portable.sh @args
exit $LASTEXITCODE
