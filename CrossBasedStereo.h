// CrossBasedStereo.h: 标准系统包含文件的包含文件
// 或项目特定的包含文件。

#pragma once

#include <iostream>
#include<vector>
#include<opencv2/opencv.hpp>

//保持C风格接口
extern "C" __declspec(dllexport)
void CBStereoMatch(uint8_t* InLeftImg, uint8_t* InRightImg,
	int InWidth, int InHeight, float* OutDispmap,
	int InMaxDisp, int InMaxArmLength,int InSimilarity,float InMaxCost);


class CBStereo
{
public:
	CBStereo(int InMaxDisp, int InMaxArmLength, int InSimilarity, float InMaxCost);
	~CBStereo();
	void match(cv::Mat& InLeftImg, cv::Mat& InRightImg, cv::Mat& OutDispmap);
private:
	int m_maxDisp;
	int m_maxArmLength;
	int m_similarity;
	float m_maxCost;
	cv::Size m_imgSize;
	struct Arm
	{
		uint8_t vp1 = 1;
		uint8_t vp2 = 1;
		uint8_t hp1 = 1;
		uint8_t hp2 = 1;
	};

	void stereoRefinement(cv::Mat& InDispmap, std::vector<std::vector<cv::Point2i>>& InRegions, cv::Mat& OutRefined);

	void computeRegion(const std::vector<Arm>& InArms, std::vector < std::vector<cv::Point2i>>& OutRegions);

	void computeArms(cv::Mat& InImg, std::vector<Arm>& OutArms);

	bool isConnected(cv::Mat& img, const cv::Vec3b& center, int row, int col);

	void computeSHMap(cv::Mat& InImgL, cv::Mat& InImgR, std::vector<float>& SHMap);

	void computeSVMap(std::vector<float>& Ehd, std::vector<float>& OutSVMap);

	void computeEHd(std::vector<Arm>& InLeftArms, std::vector<Arm>& InRightArms, std::vector<float>& InSHMap,  std::vector<float>& OutEhd);

	void computeEdp(std::vector<Arm>& InLeftArms, std::vector<Arm>& InRightArms,std::vector<float>& InSVMap, std::vector<float>& OutEdp);

	int ArmIndex(int row, int col);

	int SHMapIndex(int d, int row, int col);

	int EHdIndex(int d, int row, int col);

	int SVMapIndex(int d, int row, int col);

	int EdpIndex(int d, int row, int col);

	int RegionIndex(int row, int col);

	void winnerTakesAll(std::vector<float>& InEdp, cv::Mat& OutDispmap);
};




