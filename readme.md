# Notes and sample codes on getting Atlas 300i (Model 3000) NPU running in TK630 or D920L11 #

| nputop | v1 API |
| :---: | :---: |
| ![26123101.jpg](./26123101.jpg) | ![27010301.jpg](./cann-docker/pangu-1b/onnxruntime-cann/27010301.jpg) |

## Setup guide ##

- **Currently we are relying on a non-community DEB package. Only Debian based OS around Linux 5.4 e.g. Ubuntu 20.04 is supported.**
  - [This](https://support.huawei.com/enterprise/zh/doc/EDOC1100438837/289e2d2d) hints on available package foramts, then [this](https://support.huawei.com/enterprise/zh/doc/EDOC1100438837/2ff3e934) leads to [this](https://support.huawei.com/enterprise/zh/atlas-computing/ascend-hdk-pid-252764743/software/267603282?idAbsPath=fixnode01|23710424|251366513|22892968|252309113|252764743) as **locked resources**, then brute search in Google...
  - You should have `A300-3000-npu-driver_24.1.1.3_linux-aarch64.deb` and `A300-3000-npu-firmware_7.5.0.9.220.deb` in [serverflow](https://ftp.serverflow.ru/Firmware%20Huawei/Atlas%20300i%2032Gb%20Model%203000/), with his [Youtube video](https://www.youtube.com/watch?v=tcf0t92afJ0).
  - *His video also inspires my "WoA-WSL2-Ubuntu26.04" trick in ITAI platform.*

- Besides DKMS moudle, there are many `*.ko` in the `*.deb` package. *I don't think LLM can port it into x86*
  - Such "Model 3000" cards are marked "ARM only" even in goofish. `amd64` is only supported after "Model 3010".
  - Also, in [model spec](https://support.huawei.com/enterprise/en/doc/EDOC1100116422/eb092393/specifications), it **requires proprietary PCIe Bifurcation** `x2/x2/x2/x2`, in contrast the native PLX chip as in "Model 3010" or later.
  - Currently I'm trying to use this weird [SFF-8643 to PCIe x16 Slot Board](https://www.shinreal.com/en/products/374.html) along with a general PCIE Expansion Card.
  - Internal notes use `D100` (PCIe Device ID) or `310` (no suffix) to identify "Model 3000". *You will find all community Ascend CANN materials are not include support on this generation of NPU*.

```sh
# wget [dat_webhost]/A300-3000-npu-driver_24.1.1.3_linux-aarch64.deb
# wget [dat_webhost]/A300-3000-npu-firmware_7.5.0.9.220.deb

# As in CANN community guide, it is hardcoded to use this username
groupadd HwHiAiUser
useradd -g HwHiAiUser -d /home/HwHiAiUser -m HwHiAiUser -s /bin/bash

# Driver first. Will install as dkms module.
sudo dpkg -i A300-3000-npu-driver_24.1.1.3_linux-aarch64.deb
# Then firmware.
sudo dpkg -i A300-3000-npu-firmware_7.5.0.9.220.deb
# This is the older version npu-smi
sudo npu-smi info
```

- When it is set up correctly, your result should looks like this (with no process).

```log
user@d920l11:~$ sudo npu-smi info
+--------------------------------------------------------------------------------------------------------+
| npu-smi 24.1.1.3                                 Version: 24.1.1.3                                     |
+-------------------------------+-----------------+------------------------------------------------------+
| NPU     Name                  | Health          | Power(W)     Temp(C)           Hugepages-Usage(page) |
| Chip    Device                | Bus-Id          | AICore(%)    Memory-Usage(MB)                        |
+===============================+=================+======================================================+
| 1       310                   | OK              | 12.8         42                15    / 969           |
| 0       0                     | 0000:04:00.0    | 0            708  / 7759                             |
+===============================+=================+======================================================+
+-------------------------------+-----------------+------------------------------------------------------+
| NPU     Chip                  | Process id      | Process name             | Process memory(MB)        |
+===============================+=================+======================================================+
| 1       0                     | 210540          | python                   | 94                        |
+===============================+=================+======================================================+
```

### Extra: Clone from a known working disk drive ###

- Originally the Ubuntu 20.04 sits in a tiny Intel Optane Memory H10 16GB. **With failed attempts on USB install on 20.04** (probably because my leftover software RAID setting - 18.04 / 20.04 / deepin v23 should works without grub edit), I eventually clone it to a 256GB drive. It requires extend the volume manually.

```sh
# 256GB in /dev/nvme0n1p3
lsblk

sudo growpart /dev/nvme0n1 3
sudo pvresize /dev/nvme0n1p3
sudo lvextend -l +100%FREE -r /dev/ubuntu-vg/ubuntu-lv

# Should see 256GB in /
df -h
```

### Extra: Going full Desktop build ###

- Full ITAI desktop but with Ubuntu 20.04 or openSUSE: [BC32MBHB PT620 / TK630](./arm-desktop.md)
  - You can have GPU and WiFi to be a proper ARM desktop. NIC and USB drivers are already included in Ubuntu image.

### Extra: Realtime TUI dashboard nputop ###

- Check out [youyve/nputop](https://github.com/youyve/nputop) and [the commnity post](https://www.hiascend.com/developer/blog/details/02102182590804596107)

- Suggested to install in the [sample docker container](./cann-docker/sample/readme.md).

## Sample codes for NPU usage (CANN) ##

- **Docker container will be the best approach.**

- Minimalistic sample to get the idea: [Sample CANN container with ONNX runtime](./cann-docker/sample/readme.md)

- Now here goes the [Rabbit hole](./cann-docker/rabbit-hole/readme.md). Logs included.

- Follow a guide to make a BERT running: [hfl/rbt3](./cann-docker/bert-onnx/readme.md)

- Getting a 1B LLM running with a twisty path: [openpangu/openPangu-Embedded-1B-model](./cann-docker/pangu-1b/readme.md)
  - Eventually a custom docker container is generated, hosting a `/v1` API.

## Related Repos ##

- Full ITAI server but with Ubuntu 24.04 on RAID: [hisi_raid-sp686c-dkms](https://github.com/6DammK9/hisi_raid-sp686c-dkms)

- Less ITAI desktop but with "WoA" Win11 ARM ~~23H2~~ 26H2: [BC32MBHB TK630](https://github.com/6DammK9/tk630-win11-26h2/)
  - You need a different set of hardware for WoA drivers (Qualcomm / Nvidia based). Huawei has literally zero drivers there.
