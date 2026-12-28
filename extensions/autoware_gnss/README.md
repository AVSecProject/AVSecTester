# Autoware Eagleye integration

> **Audience:** Developers building hosted NDT + Eagleye localization for AVSecTester.
>
> **Outcome:** Build the pinned ROS adapters, native node changes and localization profile.
>
> **Prerequisites:** The [hosted Autoware setup](../../docs/examples/hosted-autoware.md),
> Docker and the external CARLA/Autoware assets described in the integration guide.

The [Eagleye integration guide](eagleye/README.md) owns the source provenance, image build,
configuration, native changes and verification instructions. This branch contains the complete
integration sources, including the CARLA adapters and native-node fixes.

From the repository root:

```bash
python3 extensions/autoware_gnss/eagleye/tools/check_sources.py
docker build -t avsectester-eagleye:gnss extensions/autoware_gnss/eagleye
```

Use the public hosted Autoware interfaces with owned assets, ports and ROS domains. Experiment
configuration generation, route evaluation, receiver-noise hooks and FusionRipper attack
profiles are supplied by the dependent `feat/gnss-fusionripper` branch. This integration branch
does not include those experiment tools or any recorded results.

## Next steps

Follow the [integration guide](eagleye/README.md) to build and check the image, then configure
hosted Autoware or use the dependent experiment extension.
