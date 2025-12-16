#include "neuroBlock.h"

int main(){
    vector<vector<float>>neuros={{10,20,30},{13,12,124}};
    neuroBlock nb(neuros);

    nb.printBlock();

    auto s = nb.shape();
    cout << "Rows: " << s.first << ", Cols: " << s.second << endl;
}

