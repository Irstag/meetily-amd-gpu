#!/usr/bin/env node
/**
 * Auto-detect GPU and run Tauri with appropriate features
 */

const { execSync } = require('child_process');
const path = require('path');
const fs = require('fs');
const os = require('os');

// Get the command (dev or build)
const command = process.argv[2];
if (!command || !['dev', 'build'].includes(command)) {
  console.error('Usage: node tauri-auto.js [dev|build]');
  process.exit(1);
}

// Detect GPU feature
let feature = '';

// Check for environment variable override first
if (process.env.TAURI_GPU_FEATURE) {
  feature = process.env.TAURI_GPU_FEATURE;
  console.log(`🔧 Using forced GPU feature from environment: ${feature}`);
} else {
  try {
    const result = execSync('node scripts/auto-detect-gpu.js', {
      encoding: 'utf8',
      stdio: ['pipe', 'pipe', 'inherit']
    });
    feature = result.trim();
  } catch (err) {
    // If detection fails, continue with no features
  }
}

console.log(''); // Empty line for spacing

// Platform-specific environment variables
const platform = os.platform();
const env = { ...process.env };

if (platform === 'linux' && feature === 'cuda') {
  console.log('🐧 Linux/CUDA detected: Setting CMAKE flags for NVIDIA GPU');
  env.CMAKE_CUDA_ARCHITECTURES = '75';
  env.CMAKE_CUDA_STANDARD = '17';
  env.CMAKE_POSITION_INDEPENDENT_CODE = 'ON';
}

if (platform === 'win32' && feature === 'vulkan') {
  console.log('🧰 Windows/Vulkan detected: Using Ninja for CMake builds');
  env.CMAKE_GENERATOR = 'Ninja';
  env.CARGO_TARGET_DIR = 'E:\\mgt';
  // CMake's Visual Studio discovery can leak instance metadata into the
  // environment on Windows. Ninja rejects that state, so clear it here.
  env.CMAKE_GENERATOR_INSTANCE = '';
  env.CMAKE_GENERATOR_PLATFORM = '';
  env.CMAKE_GENERATOR_TOOLSET = '';
  const ninjaCandidates = [
    'C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\Common7\\IDE\\CommonExtensions\\Microsoft\\CMake\\Ninja\\ninja.exe',
    'C:\\Program Files\\Microsoft Visual Studio\\2022\\BuildTools\\Common7\\IDE\\CommonExtensions\\Microsoft\\CMake\\Ninja\\ninja.exe',
  ];
  const ninjaPath = ninjaCandidates.find(candidate => fs.existsSync(candidate));
  if (ninjaPath) {
    env.CMAKE_MAKE_PROGRAM = ninjaPath;
    const ninjaDir = path.dirname(ninjaPath);
    const pathKey = Object.keys(env).find(key => key.toLowerCase() === 'path') || 'PATH';
    env[pathKey] = `${ninjaDir};${env[pathKey] || ''}`;
    console.log(`🧰 Ninja resolved at: ${ninjaPath}`);
    console.log(`🧰 Cargo target dir set to: ${env.CARGO_TARGET_DIR}`);
  } else {
    console.log('⚠️  Ninja executable not found at common Visual Studio paths; relying on PATH');
  }
}

// Build the tauri command
let tauriCmd = `tauri ${command}`;
if (feature && feature !== 'none') {
  tauriCmd += ` -- --features ${feature}`;
  console.log(`🚀 Running: tauri ${command} with features: ${feature}`);
} else {
  console.log(`🚀 Running: tauri ${command} (CPU-only mode)`);
}
console.log('');

// Execute the command
try {
  execSync(tauriCmd, { stdio: 'inherit', env });
} catch (err) {
  process.exit(err.status || 1);
}
