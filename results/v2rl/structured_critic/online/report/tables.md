### report clean best

| arm | tc | dsn | adj | adj_lo | adj_hi | supported |
|---|---|---|---|---|---|---|
| A1 | 0.2152 | 9.4324 | -0.0425 | -0.0855 | -0.0085 | True |
| C1 | 0.2252 | 8.9172 | -0.0159 | -0.0607 | 0.0231 | True |
| A2 | 0.2996 | 9.9733 | 0.0244 | -0.0051 | 0.0575 | True |
| C2 | 0.2627 | 9.7022 | -0.0037 | -0.0825 | 0.0512 | True |
| D | 0.1771 | 6.9350 | 0.0000 | -0.0000 | 0.0000 | True |

| contrast | metric | point | boot_lo | boot_hi | t_lo | t_hi | called |
|---|---|---|---|---|---|---|---|
| A2-A1 | tc | 0.0843 | 0.0584 | 0.1157 | 0.0516 | 0.1170 | higher |
| A2-A1 | dsn | 0.5409 | -0.3232 | 1.3116 | 0.2562 | 0.8255 | no detectable difference |
| A2-A1 | adj | 0.0669 | 0.0400 | 0.1019 | 0.0351 | 0.0986 | higher |
| C2-C1 | tc | 0.0375 | -0.0261 | 0.0928 | -0.0569 | 0.1319 | no detectable difference |
| C2-C1 | dsn | 0.7850 | -0.3004 | 1.8958 | -0.7435 | 2.3135 | no detectable difference |
| C2-C1 | adj | 0.0122 | -0.0316 | 0.0445 | -0.0451 | 0.0694 | no detectable difference |
| C2-A2 | tc | -0.0368 | -0.1163 | 0.0143 | -0.1463 | 0.0726 | no detectable difference |
| C2-A2 | dsn | -0.2710 | -1.1822 | 0.7050 | -1.3334 | 0.7914 | no detectable difference |
| C2-A2 | adj | -0.0281 | -0.1064 | 0.0256 | -0.1317 | 0.0755 | no detectable difference |
| A2-D | tc | 0.1224 | 0.0882 | 0.1597 | 0.1039 | 0.1409 | higher |
| A2-D | dsn | 3.0383 | 1.8485 | 4.3032 | 1.9593 | 4.1172 | higher |
| A2-D | adj | 0.0244 | -0.0051 | 0.0575 | -0.0073 | 0.0561 | no detectable difference |
| C2-D | tc | 0.0856 | 0.0060 | 0.1513 | -0.0246 | 0.1958 | no detectable difference |
| C2-D | dsn | 2.7672 | 1.9791 | 3.5967 | 2.2958 | 3.2387 | higher |
| C2-D | adj | -0.0037 | -0.0825 | 0.0512 | -0.1089 | 0.1015 | no detectable difference |
| C1-A1 | tc | 0.0100 | -0.0258 | 0.0473 | -0.0362 | 0.0562 | no detectable difference |
| C1-A1 | dsn | -0.5151 | -1.8584 | 0.7009 | -2.0551 | 1.0249 | no detectable difference |
| C1-A1 | adj | 0.0266 | -0.0204 | 0.0764 | -0.0345 | 0.0877 | no detectable difference |
| A1-D | tc | 0.0381 | 0.0050 | 0.0713 | -0.0022 | 0.0783 | no detectable difference |
| A1-D | dsn | 2.4974 | 1.1760 | 3.8096 | 1.2243 | 3.7704 | higher |
| A1-D | adj | -0.0425 | -0.0855 | -0.0085 | -0.0889 | 0.0039 | no detectable difference |
| C1-D | tc | 0.0481 | 0.0195 | 0.0796 | 0.0097 | 0.0865 | higher |
| C1-D | dsn | 1.9822 | 0.7881 | 3.1944 | 0.6356 | 3.3289 | higher |
| C1-D | adj | -0.0159 | -0.0607 | 0.0231 | -0.0723 | 0.0406 | no detectable difference |

interaction (C2-C1)-(A2-A1) adj: {"point": -0.0547, "boot_lo": -0.107, "boot_hi": -0.0128, "t_point": -0.0547, "t_lo": -0.1076, "t_hi": -0.0018, "t_df": 4, "called": "lower"}

### report medium best

| arm | tc | dsn | adj | adj_lo | adj_hi | supported |
|---|---|---|---|---|---|---|
| A1 | 0.2044 | 10.4102 | -0.0738 | -0.1135 | -0.0419 | True |
| C1 | 0.2161 | 10.0831 | -0.0526 | -0.0919 | -0.0212 | True |
| A2 | 0.3015 | 10.8271 | 0.0112 | -0.0096 | 0.0340 | True |
| C2 | 0.2683 | 10.8331 | -0.0222 | -0.0916 | 0.0254 | True |
| D | 0.1741 | 6.8325 | 0.0000 | -0.0000 | 0.0000 | True |

| contrast | metric | point | boot_lo | boot_hi | t_lo | t_hi | called |
|---|---|---|---|---|---|---|---|
| A2-A1 | tc | 0.0971 | 0.0615 | 0.1397 | 0.0471 | 0.1471 | higher |
| A2-A1 | dsn | 0.4169 | -0.6487 | 1.3204 | -0.6690 | 1.5028 | no detectable difference |
| A2-A1 | adj | 0.0850 | 0.0576 | 0.1212 | 0.0400 | 0.1211 | higher |
| C2-C1 | tc | 0.0522 | -0.0041 | 0.0989 | -0.0277 | 0.1321 | no detectable difference |
| C2-C1 | dsn | 0.7500 | -0.3216 | 1.8657 | -0.7463 | 2.2463 | no detectable difference |
| C2-C1 | adj | 0.0304 | -0.0100 | 0.0625 | -0.0215 | 0.0852 | no detectable difference |
| C2-A2 | tc | -0.0332 | -0.1123 | 0.0167 | -0.1419 | 0.0754 | no detectable difference |
| C2-A2 | dsn | 0.0060 | -1.0450 | 1.1230 | -1.0786 | 1.0906 | no detectable difference |
| C2-A2 | adj | -0.0334 | -0.1033 | 0.0125 | -0.1271 | 0.0631 | no detectable difference |
| A2-D | tc | 0.1274 | 0.0930 | 0.1668 | 0.1161 | 0.1387 | higher |
| A2-D | dsn | 3.9946 | 2.8765 | 5.0900 | 3.0641 | 4.9251 | higher |
| A2-D | adj | 0.0112 | -0.0096 | 0.0340 | -0.0070 | 0.0295 | no detectable difference |
| C2-D | tc | 0.0942 | 0.0134 | 0.1585 | -0.0148 | 0.2031 | no detectable difference |
| C2-D | dsn | 4.0006 | 3.0827 | 5.0109 | 3.0844 | 4.9168 | higher |
| C2-D | adj | -0.0222 | -0.0916 | 0.0254 | -0.1167 | 0.0752 | no detectable difference |
| C1-A1 | tc | 0.0117 | -0.0352 | 0.0566 | -0.0478 | 0.0711 | no detectable difference |
| C1-A1 | dsn | -0.3271 | -1.7776 | 0.9055 | -2.0544 | 1.4001 | no detectable difference |
| C1-A1 | adj | 0.0212 | -0.0234 | 0.0639 | -0.0380 | 0.0714 | no detectable difference |
| A1-D | tc | 0.0303 | -0.0095 | 0.0715 | -0.0271 | 0.0877 | no detectable difference |
| A1-D | dsn | 3.5777 | 2.3250 | 4.9919 | 1.8774 | 5.2781 | higher |
| A1-D | adj | -0.0738 | -0.1135 | -0.0419 | -0.1145 | -0.0241 | lower |
| C1-D | tc | 0.0420 | 0.0114 | 0.0728 | 0.0016 | 0.0824 | higher |
| C1-D | dsn | 3.2506 | 2.2645 | 4.2648 | 2.1701 | 4.3311 | higher |
| C1-D | adj | -0.0526 | -0.0919 | -0.0212 | -0.1005 | -0.0047 | lower |

interaction (C2-C1)-(A2-A1) adj: {"point": -0.0546, "boot_lo": -0.1059, "boot_hi": -0.0135, "t_point": -0.0487, "t_lo": -0.0974, "t_hi": -0.0001, "t_df": 4, "called": "lower"}

### report clean last

| arm | tc | dsn | adj | adj_lo | adj_hi | supported |
|---|---|---|---|---|---|---|
| A1 | 0.2120 | 8.9686 | -0.0307 | -0.0652 | -0.0009 | True |
| C1 | 0.2271 | 9.4001 | -0.0295 | -0.0612 | -0.0017 | True |
| A2 | 0.2801 | 10.0700 | 0.0018 | -0.0248 | 0.0304 | True |
| C2 | 0.2322 | 8.9232 | -0.0091 | -0.0709 | 0.0385 | True |
| D | 0.1771 | 6.9350 | 0.0000 | -0.0000 | 0.0000 | True |

| contrast | metric | point | boot_lo | boot_hi | t_lo | t_hi | called |
|---|---|---|---|---|---|---|---|
| A2-A1 | tc | 0.0681 | 0.0365 | 0.1029 | 0.0249 | 0.1113 | higher |
| A2-A1 | dsn | 1.1014 | -0.3395 | 2.3265 | -0.8023 | 3.0050 | no detectable difference |
| A2-A1 | adj | 0.0326 | 0.0048 | 0.0672 | -0.0077 | 0.0748 | no detectable difference |
| C2-C1 | tc | 0.0050 | -0.0842 | 0.0649 | -0.1196 | 0.1297 | no detectable difference |
| C2-C1 | dsn | -0.4769 | -1.8535 | 0.6563 | -2.1938 | 1.2401 | no detectable difference |
| C2-C1 | adj | 0.0204 | -0.0397 | 0.0661 | -0.0438 | 0.0916 | no detectable difference |
| C2-A2 | tc | -0.0479 | -0.1640 | 0.0285 | -0.2062 | 0.1103 | no detectable difference |
| C2-A2 | dsn | -1.1468 | -3.0650 | 0.5224 | -3.5625 | 1.2690 | no detectable difference |
| C2-A2 | adj | -0.0109 | -0.0766 | 0.0358 | -0.0823 | 0.0661 | no detectable difference |
| A2-D | tc | 0.1030 | 0.0691 | 0.1406 | 0.0703 | 0.1357 | higher |
| A2-D | dsn | 3.1350 | 1.8260 | 4.5017 | 1.6828 | 4.5872 | higher |
| A2-D | adj | 0.0018 | -0.0248 | 0.0304 | -0.0190 | 0.0247 | no detectable difference |
| C2-D | tc | 0.0550 | -0.0596 | 0.1358 | -0.1048 | 0.2148 | no detectable difference |
| C2-D | dsn | 1.9882 | 0.1028 | 3.5078 | -0.4068 | 4.3833 | no detectable difference |
| C2-D | adj | -0.0091 | -0.0709 | 0.0385 | -0.0806 | 0.0701 | no detectable difference |
| C1-A1 | tc | 0.0151 | -0.0238 | 0.0541 | -0.0354 | 0.0657 | no detectable difference |
| C1-A1 | dsn | 0.4315 | -0.6393 | 1.6154 | -0.9937 | 1.8567 | no detectable difference |
| C1-A1 | adj | 0.0012 | -0.0293 | 0.0315 | -0.0338 | 0.0370 | no detectable difference |
| A1-D | tc | 0.0349 | 0.0037 | 0.0658 | -0.0023 | 0.0721 | no detectable difference |
| A1-D | dsn | 2.0336 | 1.0077 | 3.1723 | 1.3515 | 2.7158 | higher |
| A1-D | adj | -0.0307 | -0.0652 | -0.0009 | -0.0645 | 0.0031 | no detectable difference |
| C1-D | tc | 0.0500 | 0.0147 | 0.0858 | 0.0026 | 0.0974 | higher |
| C1-D | dsn | 2.4651 | 1.1517 | 3.8259 | 1.0215 | 3.9087 | higher |
| C1-D | adj | -0.0295 | -0.0612 | -0.0017 | -0.0540 | -0.0043 | lower |

interaction (C2-C1)-(A2-A1) adj: {"point": -0.0121, "boot_lo": -0.0736, "boot_hi": 0.0387, "t_point": -0.0097, "t_lo": -0.0649, "t_hi": 0.0456, "t_df": 4, "called": "no detectable difference"}

### confirm clean best

| arm | tc | dsn | adj | adj_lo | adj_hi | supported |
|---|---|---|---|---|---|---|
| A1 | 0.2886 | 9.5783 | -0.0910 | -0.1325 | -0.0478 | True |
| C1 | 0.2990 | 9.2400 | -0.0679 | -0.1134 | -0.0266 | True |
| A2 | 0.3815 | 10.2803 | -0.0173 | -0.0356 | 0.0133 | True |
| C2 | 0.3380 | 9.5568 | -0.0408 | -0.1196 | 0.0207 | True |
| D | 0.2416 | 5.9033 | 0.0000 | -0.0000 | 0.0000 | True |

| contrast | metric | point | boot_lo | boot_hi | t_lo | t_hi | called |
|---|---|---|---|---|---|---|---|
| A2-A1 | tc | 0.0929 | 0.0527 | 0.1324 | 0.0394 | 0.1464 | higher |
| A2-A1 | dsn | 0.7020 | -0.3703 | 1.6857 | -0.0256 | 1.4296 | no detectable difference |
| A2-A1 | adj | 0.0737 | 0.0387 | 0.1148 | 0.0316 | 0.1149 | higher |
| C2-C1 | tc | 0.0390 | -0.0323 | 0.1045 | -0.0645 | 0.1425 | no detectable difference |
| C2-C1 | dsn | 0.3168 | -0.8221 | 1.4644 | -1.1634 | 1.7971 | no detectable difference |
| C2-C1 | adj | 0.0271 | -0.0227 | 0.0756 | -0.0380 | 0.0967 | no detectable difference |
| C2-A2 | tc | -0.0436 | -0.1301 | 0.0132 | -0.1593 | 0.0722 | no detectable difference |
| C2-A2 | dsn | -0.7235 | -1.7090 | 0.1520 | -1.6598 | 0.2128 | no detectable difference |
| C2-A2 | adj | -0.0236 | -0.1037 | 0.0302 | -0.1265 | 0.0778 | no detectable difference |
| A2-D | tc | 0.1399 | 0.1066 | 0.1772 | 0.1214 | 0.1584 | higher |
| A2-D | dsn | 4.3770 | 3.0344 | 5.9832 | 3.6377 | 5.1163 | higher |
| A2-D | adj | -0.0173 | -0.0356 | 0.0133 | -0.0405 | 0.0135 | no detectable difference |
| C2-D | tc | 0.0964 | 0.0123 | 0.1612 | -0.0201 | 0.2129 | no detectable difference |
| C2-D | dsn | 3.6535 | 2.4971 | 4.9528 | 2.8072 | 4.4998 | higher |
| C2-D | adj | -0.0408 | -0.1196 | 0.0207 | -0.1414 | 0.0657 | no detectable difference |
| C1-A1 | tc | 0.0104 | -0.0379 | 0.0556 | -0.0491 | 0.0699 | no detectable difference |
| C1-A1 | dsn | -0.3383 | -1.7210 | 0.9445 | -1.8730 | 1.1964 | no detectable difference |
| C1-A1 | adj | 0.0231 | -0.0207 | 0.0659 | -0.0362 | 0.0753 | no detectable difference |
| A1-D | tc | 0.0470 | 0.0081 | 0.0923 | -0.0060 | 0.1000 | no detectable difference |
| A1-D | dsn | 3.6750 | 2.1511 | 5.4046 | 2.2427 | 5.1073 | higher |
| A1-D | adj | -0.0910 | -0.1325 | -0.0478 | -0.1337 | -0.0398 | lower |
| C1-D | tc | 0.0574 | 0.0237 | 0.0959 | 0.0094 | 0.1054 | higher |
| C1-D | dsn | 3.3367 | 2.0704 | 4.8156 | 2.1947 | 4.4786 | higher |
| C1-D | adj | -0.0679 | -0.1134 | -0.0266 | -0.1152 | -0.0193 | lower |

interaction (C2-C1)-(A2-A1) adj: {"point": -0.0466, "boot_lo": -0.1051, "boot_hi": 0.0066, "t_point": -0.0439, "t_lo": -0.101, "t_hi": 0.0133, "t_df": 4, "called": "no detectable difference"}

