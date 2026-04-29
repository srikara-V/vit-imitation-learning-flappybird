# Flappy Bird × ViT (imitation learning)

Behavior cloning on [flappy-bird-gymnasium](https://github.com/markub3327/flappy-bird-gymnasium): record RGB + actions, freeze **ViT-Small**, embed offline, train a small **action head** (cross-entropy: flap vs no-op). Optional **QLoRA** adapts the ViT on pixels.