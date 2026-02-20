# SAFETY DISCLAIMER

## IMPORTANT WARNING

**THIS SOFTWARE IS FOR RESEARCH AND EDUCATIONAL PURPOSES ONLY.**

**DO NOT USE ON REAL ROBOTS OR IN PRODUCTION ENVIRONMENTS WITHOUT EXPERT REVIEW AND SAFETY MEASURES.**

### Safety Considerations

- This implementation lacks real-time safety systems
- No emergency stop mechanisms are implemented
- No velocity/effort limits are enforced
- No collision detection for real hardware
- No watchdog timers or safety monitors
- No fail-safe mechanisms

### Intended Use

- Academic research and education
- Simulation and algorithm development
- Learning reinforcement learning concepts
- Prototyping and experimentation

### Required Safety Measures for Real Hardware

If you intend to use this code on real robots, you MUST implement:

1. **Emergency Stop Systems**: Hardware emergency stops and software kill switches
2. **Velocity/Effort Limits**: Enforce maximum velocities and torques
3. **Collision Detection**: Real-time collision avoidance and detection
4. **Watchdog Timers**: Monitor system health and respond to failures
5. **Safety Controllers**: Implement safety-critical control loops
6. **Hardware Interlocks**: Prevent unsafe operations
7. **Expert Review**: Have robotics safety experts review all implementations

### Liability

The authors and contributors disclaim all liability for any damages, injuries, or losses resulting from the use of this software on real hardware.

**USE AT YOUR OWN RISK.**
