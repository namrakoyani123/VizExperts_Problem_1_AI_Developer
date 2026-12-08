D=../AI_sample_CAD
for r in BG_00 BG_00_TestImage BG_00_TestImage2 BG_00_TestImage3; do python part_presence.py --real $D/$r.png --cad $D/FG_00.png --mask $D/Mask_00_00.bmp --json $D/0000.json --out output/case1_$r; done
python part_presence.py --real $D/TestCase2/BG_00.png --cad $D/TestCase2/FG_00.png --mask $D/TestCase2/Mask_00_00.bmp --json $D/TestCase2/0000.json --out output/case2_BG_00
