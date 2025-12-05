#!/bin/bash

# ===========================================
# CI/CD Setup Script for Churn Prediction
# ===========================================

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}"
echo "╔════════════════════════════════════════════════╗"
echo "║     Churn Prediction CI/CD Setup Script        ║"
echo "╚════════════════════════════════════════════════╝"
echo -e "${NC}"

# Function to print section headers
section() {
    echo -e "\n${YELLOW}━━━ $1 ━━━${NC}\n"
}

# Function to print success messages
success() {
    echo -e "${GREEN}✓ $1${NC}"
}

# Function to print info messages
info() {
    echo -e "${BLUE}ℹ $1${NC}"
}

# Function to print error messages
error() {
    echo -e "${RED}✗ $1${NC}"
}

# Check if gh CLI is installed
check_gh_cli() {
    if ! command -v gh &> /dev/null; then
        error "GitHub CLI (gh) is not installed"
        info "Install it from: https://cli.github.com/"
        return 1
    fi
    success "GitHub CLI found"
    return 0
}

# Check if Vercel CLI is installed
check_vercel_cli() {
    if ! command -v vercel &> /dev/null; then
        error "Vercel CLI is not installed"
        info "Installing Vercel CLI..."
        npm install -g vercel
    fi
    success "Vercel CLI found"
    return 0
}

# Step 1: Verify Prerequisites
section "Step 1: Checking Prerequisites"

check_gh_cli
GH_AVAILABLE=$?

check_vercel_cli

if ! command -v docker &> /dev/null; then
    error "Docker is not installed (optional but recommended)"
else
    success "Docker found"
fi

# Step 2: Link Vercel Project
section "Step 2: Setting up Vercel"

if [ -d "frontend/.vercel" ]; then
    success "Vercel project already linked"
else
    info "Linking Vercel project..."
    cd frontend
    vercel link
    cd ..
    success "Vercel project linked"
fi

# Extract Vercel IDs
if [ -f "frontend/.vercel/project.json" ]; then
    VERCEL_PROJECT_ID=$(cat frontend/.vercel/project.json | grep -o '"projectId":"[^"]*"' | cut -d'"' -f4)
    VERCEL_ORG_ID=$(cat frontend/.vercel/project.json | grep -o '"orgId":"[^"]*"' | cut -d'"' -f4)
    success "Found Vercel Project ID: $VERCEL_PROJECT_ID"
    success "Found Vercel Org ID: $VERCEL_ORG_ID"
fi

# Step 3: GitHub Secrets Setup
section "Step 3: GitHub Repository Secrets"

if [ $GH_AVAILABLE -eq 0 ]; then
    info "Let's set up your GitHub secrets."
    info "You'll need your Vercel token from: https://vercel.com/account/tokens"
    echo ""
    
    read -p "Do you want to set up GitHub secrets now? (y/n): " SETUP_SECRETS
    
    if [ "$SETUP_SECRETS" = "y" ]; then
        read -sp "Enter your Vercel token: " VERCEL_TOKEN
        echo ""
        
        info "Setting GitHub secrets..."
        
        gh secret set VERCEL_TOKEN --body "$VERCEL_TOKEN"
        success "VERCEL_TOKEN set"
        
        gh secret set VERCEL_ORG_ID --body "$VERCEL_ORG_ID"
        success "VERCEL_ORG_ID set"
        
        gh secret set VERCEL_PROJECT_ID --body "$VERCEL_PROJECT_ID"
        success "VERCEL_PROJECT_ID set"
        
        success "All Vercel secrets configured!"
    else
        info "Skipping GitHub secrets setup"
        info "You can manually add these secrets in GitHub Settings → Secrets:"
        echo "  - VERCEL_TOKEN"
        echo "  - VERCEL_ORG_ID: $VERCEL_ORG_ID"
        echo "  - VERCEL_PROJECT_ID: $VERCEL_PROJECT_ID"
    fi
else
    info "Please manually add these secrets in GitHub Settings → Secrets:"
    echo "  - VERCEL_TOKEN (from https://vercel.com/account/tokens)"
    echo "  - VERCEL_ORG_ID: $VERCEL_ORG_ID"
    echo "  - VERCEL_PROJECT_ID: $VERCEL_PROJECT_ID"
fi

# Step 4: Vercel Environment Variables
section "Step 4: Vercel Environment Variables"

info "Setting production environment variables in Vercel..."
cd frontend

read -p "Enter your production API URL (default: https://api.example.com): " API_URL
API_URL=${API_URL:-"https://api.example.com"}

vercel env add NEXT_PUBLIC_API_URL production <<< "$API_URL" 2>/dev/null || info "Variable may already exist"
success "Environment variables configured"

cd ..

# Step 5: Local Testing
section "Step 5: Local Testing"

info "Testing frontend build..."
cd frontend
npm run build
success "Frontend build successful!"
cd ..

info "Testing Python linting..."
if command -v flake8 &> /dev/null; then
    flake8 src/ --max-line-length=100 --ignore=E501,W503 || info "Linting warnings found (non-critical)"
    success "Python linting completed"
else
    info "flake8 not installed, skipping lint check"
fi

# Step 6: Summary
section "Setup Complete!"

echo -e "${GREEN}"
echo "╔════════════════════════════════════════════════════════════╗"
echo "║                    🎉 All Done!                            ║"
echo "╠════════════════════════════════════════════════════════════╣"
echo "║                                                            ║"
echo "║  Your CI/CD pipeline is ready!                             ║"
echo "║                                                            ║"
echo "║  What happens now:                                         ║"
echo "║  • Push to 'main' → Deploys to production                  ║"
echo "║  • Open a PR → Creates preview deployment                  ║"
echo "║  • Weekly → Model retraining check (mlops.yml)             ║"
echo "║                                                            ║"
echo "║  Manual deployment:                                        ║"
echo "║    cd frontend && vercel --prod                            ║"
echo "║                                                            ║"
echo "║  Documentation:                                            ║"
echo "║    docs/CI_CD_SETUP.md                                     ║"
echo "║                                                            ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# Optional: Show next steps
echo -e "\n${YELLOW}Next steps:${NC}"
echo "1. Commit and push your changes:"
echo "   git add ."
echo "   git commit -m 'Set up CI/CD pipeline'"
echo "   git push origin main"
echo ""
echo "2. Check GitHub Actions for build status"
echo "3. Visit your Vercel dashboard to see the deployment"
