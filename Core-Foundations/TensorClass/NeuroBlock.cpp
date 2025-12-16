
//defining data storage
#include <iostream>
#include <vector>
#include <stdexcept>
#include <random>

using namespace std;

template<typename T>
int ndim_global(const T&){return 0;}

template<typename T>
int ndim_global(const vector<T>& v){return 1+ ndim_global(T());}


class neuroBlock{
	public:


//########################## DEFINING THE MAIN NEUROS
		vector<vector<float>> neuros;
	neuroBlock(vector<vector<float>> provided_neuros){
		neuros=provided_neuros;

	}


//###################################FOR PRINTING
	void printBlock(){
		for(int i=0;i<neuros.size();i++){
			for (int j=0;j<neuros[i].size();j++){
			cout<<neuros[i][j]<<"|";
			}
			cout<<"\n";
			for(int i =0;i<neuros.size()*5;i++){
				cout<<"-";
			}
			cout<<"\n";
			
		}
	}
	pair<int,int> shape(){
		return {neuros.size(),neuros[0].size()};
	}
	int ndim(){
		return ndim_global(neuros);
	}

	int size(){
		return neuros.size()*neuros[0].size();
	}

//############################################ ADDITION OF NEUROBLOCKS

	vector<vector<float>> addition(neuroBlock neuro2){
		if (neuros.size()!=neuro2.neuros.size()){
			throw runtime_error("Neuros should be of same side.");
	
		}

		vector<vector<float>> result={};

		for (int i=0;i<neuros.size();i++){
			vector<float> rowth={};
			for (int j=0 ;j<neuros[i].size();j++){
				float x=neuros[i][j]+neuro2.neuros[i][j];
				rowth.push_back(x);
				
			
			}
			result.push_back(rowth);

		}
	
	
		return result;
	}

//################################### SUBTRACTION FOR NEUROBLOCKS
	vector<vector<float>> subtract(neuroBlock neuro2){
		if (neuros.size()!=neuro2.neuros.size()){
			throw runtime_error("Neuros should be of same side.");
	
		}

		vector<vector<float>> result={};

		for (int i=0;i<neuros.size();i++){
			vector<float> rowth={};
			for (int j=0 ;j<neuros[i].size();j++){
				float x=neuros[i][j]-neuro2.neuros[i][j];
				rowth.push_back(x);
				
			
			}
			result.push_back(rowth);

		}
	
	
		return result;
	}



//#########################################  MATMUL FOR NEUROS
	   vector<vector<float>> matmul(neuroBlock neuro2){
        if (neuros[0].size() != neuro2.neuros.size()){
            throw runtime_error("Incompatible size of Neuros for Multiplication.");
        }

        vector<vector<float>> result;

        for(int i = 0; i < neuros.size(); i++){
            vector<float> rowth;
            for(int j = 0; j < neuro2.neuros[0].size(); j++){
                float current = 0;
                for(int k = 0; k < neuros[0].size(); k++){
                    current += neuros[i][k] * neuro2.neuros[k][j];
                }
                rowth.push_back(current);
            }
            result.push_back(rowth);
}

        return result;
    }  


//##########################################  TRANSPOSE

	vector<vector<float>> T(){
			
			vector<vector<float>> result(neuros[0].size(),vector<float>(neuros.size()));
		for(int i =0;i<neuros[0].size();i++){

			for (int j =0; j<neuros.size();j++){
				result[i][j]=neuros[j][i];

			}

		}		

		return result;


	}
//##################################### DOT PRODUCT
	vector<vector<float>> dotproduct(neuroBlock neuro2){
		
		if (neuros[0].size()!=neuro2.neuros.size()){
throw runtime_error("Incompatible Matrix Size for Dot Product.");
		}

		vector<vector<float>> result={};
		for(int i=0;i<neuros.size();i++){
			vector<float>rowth={};
			for(int j =0;j<neuro2.neuros[0].size();j++){
				float row=0;
				for (int k=0;k<neuros[0].size();k++){
						row+=neuros[i][k]*neuro2.neuros[k][j];

						}
				rowth.push_back(row);
			}
			result.push_back(rowth);
	
		}
		return result;
	
	

	}

//########################### RESHAPING

//##### FLATTENING
vector<float> flat(){

	vector<float> result={};

	for (int i=0;i<neuros.size();i++){

	for (int j =0;j<neuros[0].size();j++){

		result.push_back(neuros[i][j]);


	}

	}

return result;
}

// ######## RESHAPING

vector<vector<float>> reshape(pair<int,int> dims){

	if((dims.first*dims.second) != (neuros.size()*neuros[0].size())){

throw runtime_error("Invalid dimensions for reshaping.");
	}
	int rows=dims.first;
	int columns=dims.second;
vector<vector<float>> result(rows,vector<float>(columns));
	vector<float> flattened_matrix=this->flat();


		int element=0;
		for (int i=0;i<rows;i++){

for (int j=0;j<columns;j++){
		
		result[i][j]=flattened_matrix[element];
		element++;

}
		}
	
return result;
}


//################## RANDOM VALUES

vector<vector<float>> zeroes(pair<int,int> dims){
int rows=dims.first;
int columns=dims.second;
vector<vector<float>> result(rows,vector<float>(columns));

for(int i=0;i<rows;i++){
for(int j=0;j<columns;j++){

result[i][j]=0;
}

}



return result;
}

//### ONES
vector<vector<float>> ones(pair<int,int> dims){
int rows=dims.first;
int columns=dims.second;
vector<vector<float>> result(rows,vector<float>(columns));

for(int i=0;i<rows;i++){
for(int j=0;j<columns;j++){

result[i][j]=1;
}

}



return result;
}
//################# RANDOM 
vector<vector<float>> random(pair<int,int> dims,pair<float,float> range){

random_device rd;
    mt19937 gen(rd());           
   uniform_real_distribution<float> dis(range.first, range.second); 


    


int rows=dims.first;
int columns=dims.second;
vector<vector<float>> result(rows,vector<float>(columns));

for(int i=0;i<rows;i++){
for(int j=0;j<columns;j++){
float random_number = dis(gen);

result[i][j]= random_number;
}

}



return result;
}



};


int main(){

vector<vector<float>>neuros={{10,20,30},{13,12,124}};
neuroBlock neuroblock(neuros);
neuroblock.printBlock();

auto s = neuroblock.shape();
cout << "Rows: " << s.first << ", Cols: " << s.second << endl;

cout<<"NDIMS : "<<neuroblock.ndim()<<endl;
cout<<"SIZE : "<<neuroblock.size()<<endl;


neuroBlock neuroblock2(neuroblock.T());

auto result=neuroblock.random({3,2},{0.1f,1.0f});


for(int i =0;i<result.size();i++){

	for (int j =0;j<result[0].size();j++){

	cout<<result[i][j];
cout<<" ";
	}
	cout << endl;
	

}


}
