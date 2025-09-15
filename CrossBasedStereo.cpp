#include"CrossBasedStereo.h"
#include<opencv2/opencv.hpp>
#include<numeric>

void CBStereoMatch(uint8_t* InLeftImg, uint8_t* InRightImg, int InWidth,
	int InHeight, float* OutDispmap, int InMaxDisp,
	int InMaxArmLength, int InSimilarity, float InMaxCost)
{
	cv::Mat leftImg(InHeight, InWidth, CV_8UC3, InLeftImg);
	cv::Mat rightImg(InHeight, InWidth, CV_8UC3, InRightImg);
	CBStereo cbs(InMaxDisp, InMaxArmLength, InSimilarity, InMaxCost);
	cv::Mat disp;
	cbs.match(leftImg, rightImg, disp);
	memcpy(OutDispmap, disp.data, InWidth * InHeight * sizeof(float));
}

void CBStereo::stereoRefinement(cv::Mat& InDispmap,std::vector<std::vector<cv::Point2i>> & InRegions, cv::Mat& OutRefined)
{
	int rows = InDispmap.rows;
	int cols = InDispmap.cols;
	OutRefined = cv::Mat::zeros(InDispmap.size(), CV_32FC1);

	// 存储每个区域的投票结果
	std::vector<float> regionDispVote(InRegions.size(), 0.0f);

	for (size_t rid = 0; rid < InRegions.size(); ++rid)
	{
		std::unordered_map<int, int> hist;  // 视差值 -> 频率
		hist.reserve(InRegions[rid].size());

		for (auto& pt : InRegions[rid])
		{
			float d = InDispmap.at<float>(pt.y, pt.x);
			if (d > 0) {
				int dInt = static_cast<int>(std::round(d)); // 转成整数投票
				hist[dInt]++;
			}
		}

		if (hist.empty()) {
			regionDispVote[rid] = 0.0f; // 区域没有有效值
		}
		else {
			// 找频率最高的那个视差
			int bestDisp = 0;
			int bestCount = -1;
			for (auto& kv : hist) {
				if (kv.second > bestCount) {
					bestCount = kv.second;
					bestDisp = kv.first;
				}
			}
			regionDispVote[rid] = static_cast<float>(bestDisp);
		}
	}

	// 写回结果
	for (int row = 0; row < rows; ++row)
	{
		float* refinedPtr = OutRefined.ptr<float>(row);
		for (int col = 0; col < cols; ++col)
		{
			int rid = RegionIndex(row, col);
			refinedPtr[col] = regionDispVote[rid];
		}
	}
}

void CBStereo::computeRegion(const std::vector<Arm>& InArms, std::vector<std::vector<cv::Point2i>>& OutRegions)
{
	OutRegions.clear();
	OutRegions.resize(InArms.size());
	int width = m_imgSize.width;
	int height = m_imgSize.height;
	for (int row = 0; row < height; ++row)
	{
		for (int col = 0; col < width; ++col)
		{
			int currentIndex = row * width + col;
			// Compute the region for each pixel based on its arms
			std::vector<cv::Point2i> region;
			for (int i = -InArms[currentIndex].vp1; i <= InArms[currentIndex].vp2; ++i)
			{
				if (row + i < 0 || row + i >= height)
				{
					continue;
				}
				int colstart = col - InArms[currentIndex].hp1;
				int colend = col + InArms[currentIndex].hp2;
				for (int colindex = colstart; colindex <= colend; ++colindex)
				{
					if (colindex < 0 || colindex >= width)
					{
						continue;
					}
					region.push_back(cv::Point2i(colindex, row + i));
				}
			}
			OutRegions[currentIndex] = region;
		}
	}
}

void CBStereo::computeArms(cv::Mat& InImg, std::vector<Arm>& OutArms)
{
	OutArms.resize(InImg.rows * InImg.cols);
	int imgcols = InImg.cols;
	for (int row = 0; row < InImg.rows; ++row)
	{
		const cv::Vec3b* ptr = InImg.ptr<cv::Vec3b>(row); // 一行的起始指针

		for (int col = 0; col < InImg.cols; ++col)
		{
			// Initialize arms for each pixel
			//find Vp1
			cv::Vec3b centerPixel = ptr[col];
			for (int armStartIndex = 1; armStartIndex <= m_maxArmLength; ++armStartIndex)
			{
				if (row - armStartIndex < 0 || !isConnected(InImg, centerPixel, row - armStartIndex, col))
				{
					OutArms[ArmIndex(row,col)].vp1 = std::max(1, armStartIndex - 1);
					break;
				}
				if (armStartIndex == m_maxArmLength)
				{
					OutArms[ArmIndex(row, col)].vp1 = m_maxArmLength;
				}
			}

			//find Vp2
			for (int armStartIndex = 1; armStartIndex <= m_maxArmLength; ++armStartIndex)
			{
				if (row + armStartIndex >= InImg.rows || !isConnected(InImg, centerPixel, row + armStartIndex, col))
				{
					OutArms[ArmIndex(row, col)].vp2 = std::max(1, armStartIndex - 1);
					break;
				}
				if (armStartIndex == m_maxArmLength)
				{
					OutArms[ArmIndex(row, col)].vp2 = m_maxArmLength;
				}
			}

			//find Hp1
			for (int armStartIndex = 1; armStartIndex <= m_maxArmLength; ++armStartIndex)
			{
				if (col - armStartIndex < 0 || !isConnected(InImg, centerPixel, row, col - armStartIndex))
				{
					OutArms[ArmIndex(row, col)].hp1 = std::max(1, armStartIndex - 1);
					break;
				}
				if (armStartIndex == m_maxArmLength)
				{
					OutArms[ArmIndex(row, col)].hp1 = m_maxArmLength;
				}
			}

			//find Hp2
			for (int armStartIndex = 1; armStartIndex <= m_maxArmLength; ++armStartIndex)
			{
				if (col + armStartIndex >= InImg.cols || !isConnected(InImg, centerPixel, row, col + armStartIndex))
				{
					OutArms[ArmIndex(row, col)].hp2 = std::max(1, armStartIndex - 1);
					break;
				}
				if (armStartIndex == m_maxArmLength)
				{
					OutArms[ArmIndex(row, col)].hp2 = m_maxArmLength;
				}
			}
		}
	}
}

bool CBStereo::isConnected(cv::Mat& InImg, const cv::Vec3b& InCenter, int InRow, int InCol)
{
	cv::Vec3b& pixelValue = InImg.at<cv::Vec3b>(InRow, InCol);
	int rdiff = std::abs(pixelValue[0] - InCenter[0]);
	int bdiff = std::abs(pixelValue[1] - InCenter[1]);
	int gdiff = std::abs(pixelValue[2] - InCenter[2]);
	int maxValue = std::max({ rdiff, bdiff, gdiff });
	if (maxValue < m_similarity)
	{
		return true;
	}
	else
	{
		return false;
	}
}

void CBStereo::computeSHMap(cv::Mat& InImgL, cv::Mat& InImgR, std::vector<float>& OutSHMap)
{
	OutSHMap.clear();
	OutSHMap.resize(InImgL.rows * InImgL.cols * m_maxDisp);
	for(int d = 1;d <= m_maxDisp; ++d)
	{
		for(int row = 0; row < InImgL.rows; ++row)
		{
			const cv::Vec3b* leftPtr = InImgL.ptr<cv::Vec3b>(row);
			const cv::Vec3b* rightPtr = InImgR.ptr<cv::Vec3b>(row);
			for(int col = 0; col < InImgL.cols; ++col)
			{
				float currentCost = 0;
				if (col - d < 0)
				{
					currentCost = 0;
				}
				else
				{
					float b = std::abs(leftPtr[col][0] - rightPtr[col - d][0]);
					float g = std::abs(leftPtr[col][1] - rightPtr[col - d][1]);
					float r = std::abs(leftPtr[col][2] - rightPtr[col - d][2]);
					currentCost = std::min((b+g+r), m_maxCost);
				}
				float lastSum = 0;
				if (col - 1 >= 0)
				{
					lastSum = OutSHMap[SHMapIndex(d, row, col - 1)];
				}
				OutSHMap[SHMapIndex(d, row, col)] = lastSum + currentCost;
			}
		}
	}
}

void CBStereo::computeSVMap(std::vector<float>& Ehd, std::vector<float>& OutSVMap)
{
	OutSVMap.clear();
	OutSVMap.resize(m_imgSize.height * m_imgSize.width * m_maxDisp);
	int rows = m_imgSize.height;
	int cols = m_imgSize.width;
	for (int d = 1; d <= m_maxDisp; ++d)
	{
		for (int col = 0; col < cols; ++col)
		{
			for(int row = 0;row < rows;++row)
			{
				float currentCost = Ehd[EHdIndex(d, row, col)];
				float lastSum = 0;
				if (row > 0)
				{
					lastSum = OutSVMap[SVMapIndex(d, row - 1, col)];
				}
				OutSVMap[SVMapIndex(d, row, col)] = lastSum + currentCost;
			}
		}
	}
}

void CBStereo::computeEHd(std::vector<Arm>& InLeftArms, std::vector<Arm>& InRightArms, std::vector<float>& InSHMap, std::vector<float>& OutEhd)
{
	OutEhd.clear();
	OutEhd.resize(m_maxDisp * m_imgSize.height * m_imgSize.width);
	int cols = m_imgSize.width;
	for(int d = 1;d <= m_maxDisp;++d)
	{
		for(int row = 0;row < m_imgSize.height;++row)
		{
			for (int col = 0;col < m_imgSize.width;++col)
			{
				if(col-d < 0)
				{
					OutEhd[EHdIndex(d, row, col)] = 0;
					continue;
				}
				Arm& leftArm = InLeftArms[ArmIndex(row, col)];
				Arm& rightArm = InRightArms[ArmIndex(row, col - d)];
				int leftStartPro = col-leftArm.hp1 - d;
				int leftEndPro = col+leftArm.hp2 - d;
				int rightStart = col-d-rightArm.hp1;
				int rightEnd = col-d+rightArm.hp2;
				int overlapStart = std::max(leftStartPro, rightStart);
				overlapStart = std::max(overlapStart, 0);
				int overlapEnd = std::min(leftEndPro, rightEnd);
				overlapEnd = std::min(overlapEnd, m_imgSize.width-1);
				int leftOverlapStart = overlapStart + d	;
				int leftOverlapEnd = overlapEnd + d;	
				leftOverlapStart =std::max(leftOverlapStart, 0);
				leftOverlapEnd = std::min(leftOverlapEnd, m_imgSize.width - 1);
				float sumH = InSHMap[SHMapIndex(d, row, leftOverlapEnd)] - InSHMap[SHMapIndex(d, row, std::max(leftOverlapStart - 1,0))];
				OutEhd[EHdIndex(d, row, col)] = sumH;
			}
		}
	}
}

void CBStereo::computeEdp(std::vector<Arm>& InLeftArms, std::vector<Arm>& InRightArms,std::vector<float>& InSVMap,  std::vector<float>& OutEdp)
{
	OutEdp.clear();
	OutEdp.resize(m_imgSize.height * m_imgSize.width*m_maxDisp);
	int rows = m_imgSize.height;
	int cols = m_imgSize.width;
	for(int d = 1;d <= m_maxDisp;++d)
	{
		for (int col = 0;col < cols;++col)
		{ 
			for (int row = 0;row < rows;++row)
			{
				if(col - d < 0)
				{
					OutEdp[EdpIndex(d, row, col)] = 0;
					continue;
				}
				Arm& leftArm = InLeftArms[ArmIndex(row, col)];
				Arm& rightArm = InRightArms[ArmIndex(row, col - d)];
				int rowStartL = row - leftArm.vp1;
				int rowEndL = row + leftArm.vp2;
				int rowStartR = row - rightArm.vp1;
				int rowEndR = row + rightArm.vp2;
				int startOverlap = std::max(rowStartL, rowStartR);
				startOverlap = std::max(startOverlap, 0);
				int endOverlap = std::min(rowEndL, rowEndR);
				endOverlap = std::min(endOverlap, m_imgSize.height - 1);
				OutEdp[EdpIndex(d, row, col)] = InSVMap[SVMapIndex(d, endOverlap, col)] - InSVMap[SVMapIndex(d, std::max(startOverlap - 1,0), col)];
			}
		}
	}

}

int CBStereo::ArmIndex(int row, int col)
{
	return row * m_imgSize.width + col;
}

int CBStereo::SHMapIndex(int d, int row, int col)
{
	return (d-1)* m_imgSize.height*m_imgSize.width  + row * m_imgSize.width + col;
}

int CBStereo::EHdIndex(int d, int row, int col)
{
	return (d - 1) * m_imgSize.height * m_imgSize.width + row * m_imgSize.width + col;
}

int CBStereo::SVMapIndex(int d, int row, int col)
{
	return (d - 1) * m_imgSize.height * m_imgSize.width + row * m_imgSize.width + col;
}

int CBStereo::EdpIndex(int d, int row, int col)
{
	return (d - 1) * m_imgSize.height * m_imgSize.width + row * m_imgSize.width + col;
}

int CBStereo::RegionIndex(int row, int col)
{
	return row * m_imgSize.width + col;
}

void CBStereo::winnerTakesAll(std::vector<float>& InEdp, cv::Mat& OutDispmap)
{
	int rows = m_imgSize.height;
	int cols = m_imgSize.width;
	OutDispmap = cv::Mat::zeros(m_imgSize, CV_32FC1);
	for(int row = 0;row < rows;++row)
	{
		float* dispPtr = OutDispmap.ptr<float>(row);
		for(int col = 0;col < cols;++col)
		{
			float minCost = std::numeric_limits<float>::max();
			int bestD = 0;
			for(int d = 1;d <= m_maxDisp;++d)
			{
				if(col - d < 0)
				{
					continue;
				}
				float cost = InEdp[EdpIndex(d, row, col)];
				if (cost < minCost)
				{
					minCost = cost;
					bestD = d;
				}
			}
			dispPtr[col] = bestD;
		}
	}
}

CBStereo::CBStereo(int InMaxDisp, int InMaxArmLength, int InSimilarity, float InMaxCost)
{
	m_maxArmLength = InMaxArmLength;
	m_maxCost = InMaxCost;
	m_maxDisp = InMaxDisp;
	m_similarity = InSimilarity;
}

CBStereo::~CBStereo()
{
}

void CBStereo::match(cv::Mat& InLeftImg, cv::Mat& InRightImg, cv::Mat& OutDispmap)
{
	cv::Mat leftBlur, rightBlur;
	m_imgSize = InLeftImg.size();
	cv::medianBlur(InLeftImg, leftBlur, 3);
	cv::medianBlur(InRightImg, rightBlur, 3);
	std::vector<Arm> leftArms, rightArms;
	computeArms(leftBlur, leftArms);	
	computeArms(rightBlur, rightArms);
	std::vector<float> SHMap;
	computeSHMap(leftBlur, rightBlur, SHMap);
	std::vector<float> Ehd;
	computeEHd(leftArms, rightArms, SHMap,  Ehd);
	std::vector<float> SVMap;
	computeSVMap(Ehd, SVMap);
	std::vector<float> Edp;
	computeEdp(leftArms, rightArms,SVMap, Edp);
	cv::Mat initialDisp;
	winnerTakesAll(Edp, initialDisp);
	std::vector<std::vector<cv::Point2i>> leftRegions;
	computeRegion(leftArms, leftRegions);
	stereoRefinement(initialDisp, leftRegions, OutDispmap);
}
