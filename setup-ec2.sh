cat << 'EOF' > setup-ec2.sh
#!/usr/bin/env bash
set -e

if [ ! -f /swapfile ]; then
  sudo fallocate -l 4G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

sudo apt-get update && sudo apt-get upgrade -y
sudo apt-get install -y \
  docker.io \
  docker-compose-v2 \
  ffmpeg \
  fonts-dejavu-core \
  fontconfig \
  git \
  curl

sudo fc-cache -fv
sudo usermod -aG docker $USER
mkdir -p ~/video-bot/temp
EOF

chmod +x setup-ec2.sh && ./setup-ec2.sh && newgrp docker
