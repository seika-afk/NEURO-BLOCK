#include "../TensorClass/neuroBlock.h"
#include <vector>
#include <typeinfo>
#include <iostream>
#include <cmath>
#include <algorithm>
using namespace std;
class AcFn{
	public:
	


//####################### RELU

//single number
		float ReLU(float num){return max(0.0f,num);}

//for vector 
 		vector<float> ReLU(vector<float> v){
			vector<float> result=v;
			for (auto &x: result){
				x=max(0.0f,x);

			}
			return result;

		}
// for matrix

		vector<vector<float>> ReLU(const vector<vector<float>>& m){
		
			vector<vector<float>> result=m;
			for(auto& row:result){
				for(auto& x:row){

					x=max(0.0f,x);
				}
		
			}
			return result ;

		}

//############################ SIGMOID


//single number
		float sigmoid(float num){
			double res=1.0f/(1.0f + exp(-num));
			//for the purpose of rounding off
			return round(res*1e6)/1e6;
		}

//for vector 
 		vector<float> sigmoid(vector<float> v){
			vector<float> result=v;
			for (auto &x: result){
				x= round((1.0f / (1.0f + exp(-x))) * 1e6) / 1e6;

			}
			return result;

		}
// for matrix

		vector<vector<float>> sigmoid(const vector<vector<float>>& m){
		
			vector<vector<float>> result=m;
			for(auto& row:result){
				for(auto& x:row){

				 x = std::round((1.0f / (1.0f + std::exp(-x))) * 1e6) / 1e6;				
		
			}}
			return result ;

		}



		



};



int main() {
    vector<vector<float>> neuros = {{10, -20, 30}, {-40, 50, -60}};
    neuroBlock nb(neuros);
    nb.printBlock();

    AcFn ac;
    auto activated = ac.sigmoid(neuros);

    cout << "After Sigmoid:\n";
    for (auto& row : activated) {
        for (auto& x : row) cout << x << " ";
        cout << "\n";
       	}
}
