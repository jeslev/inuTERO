#!/bin/bash

for i in {0..109}
do
    ts python xgb_c.py $i
done

